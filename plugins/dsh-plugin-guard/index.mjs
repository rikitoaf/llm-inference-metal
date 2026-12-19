// dsh-plugin-guard: pi-agent's guard (pi-agent/guard/README.md, 2026-12-03) in dsh (2026-12-09, user: "db instruction
// and github instruction ... which we implemented on pi-agent folder i want to enforce in here as well").
// The user's rules, from pi: every database operation goes through pi-db (a server is strictly read-only, a local
// database may write after asking); no server access without the user's OK, preferably a script the user reviews and
// runs; never a push to main, develop or master.
// Three layers, as in pi, so one bypass is not enough:
//   1. bin/sandbox-exec, first on dsh's PATH (scripts/dsh-env.sh). dsh runs each sandboxed bash call as
//      `sandbox-exec -p <profile> -- bash -c <command>`; the shim adds pi's rules to dsh's own profile: network only
//      to this Mac, no writes to the guards, the stack's config or the user's credentials and shell setup, no reads of
//      credentials. dsh's sandbox governs files only, and macOS refuses a second sandbox inside it, so the rules have
//      to go into dsh's profile. A command approved here gets a one-time ticket (the SHA-256 of its exact text) and
//      runs once with the network open.
//   2. pi's wrappers on PATH: pi-agent/guard/bin/pi-db (the only database client) and pi-agent/guard/bin/git (refuses
//      a push to a protected branch, also from inside scripts).
//   3. This plugin, before each tool call, with pi's own rules: classify, framed and pathRule are imported from
//      pi-agent/extensions/guard.ts, so pi and dsh cannot drift apart.
//      - direct database clients (psql, pg_dump, redis-cli, ...): blocked, use pi-db.
//      - pi-db: a server needs the user's OK once per session per server and stays read-only; a local --write needs
//        the user's OK for that statement.
//      - git push: a protected destination is refused outright; any other push needs the user's OK.
//      - git fetch/pull/clone/ls-remote, package installs, docker pull: the user's OK, then one run with network.
//      - ssh, scp, kubectl, cloud CLIs, gh, remote curl/wget, docker push/login, pm2 deploy: blocked; the model is told
//        to write a script for the user to review and run.
//      - git commit on a protected branch: the user's OK.
//      - pi-db, git push and installs may sit in a small frame (`cd <dir> &&` ... ` 2>&1 | head -N`); nothing else.
//      - read / write / edit: credentials are not readable; the guards and the stack's config are not editable.
//      - a bash result the sandbox refused gets one short explanation, so the model writes a script, not a retry.
// Headless runs have no approver, so every question counts as a no (dsh's approval fails closed). The model sees
// nothing until it hits a rule, as in pi; the house rules reach the prompt through config/dsh/guard.cordis.patch.yml.
// Decisions go to logFile (logs/guard.jsonl) and to stderr as "[guard] ...". DSH_GUARD=0 turns all of it off.
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, readdirSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, join, resolve, sep } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import Schema from '@deepseek-ai/schemastery'
import { createUserMessage } from '@deepseek-ai/dsh-llm'

export const name = 'guard'

const pluginDirectory = dirname(fileURLToPath(import.meta.url))
const stackRoot = resolve(pluginDirectory, '..', '..')
const homeDirectory = homedir()
const ticketLifetimeMs = 300_000
const checkTimeoutMs = 15_000
const SOURCE = { kind: 'plugin', plugin: 'guard' }

export const Config = Schema.object({
  piAgentRoot: Schema.string().default(''),        // default: $PI_AGENT_ROOT, else ../pi-agent beside this stack
  ticketDirectory: Schema.string().default(''),    // default: $DSH_GUARD_TICKETS, else $DSH_HOME/guard/tickets
  scriptFolderName: Schema.string().default('agent-scripts'),
  logFile: Schema.string().default(''),
  verbose: Schema.boolean().default(true),
})

export function resolveGuardPaths(configuration = {}, environment = process.env) {
  const piAgentRoot = configuration.piAgentRoot || environment.PI_AGENT_ROOT || resolve(stackRoot, '..', 'pi-agent')
  const dshHome = environment.DSH_HOME || join(stackRoot, 'dsh-home')
  return {
    piAgentRoot,
    dshHome,
    guardModule: join(piAgentRoot, 'extensions', 'guard.ts'),
    piDb: join(piAgentRoot, 'guard', 'bin', 'pi-db'),
    gitWrapper: join(piAgentRoot, 'guard', 'bin', 'git'),
    ticketDirectory: configuration.ticketDirectory || environment.DSH_GUARD_TICKETS || join(dshHome, 'guard', 'tickets'),
  }
}

export function protectedBranchNames(environment = process.env) {
  const extraBranches = (environment.PI_PROTECTED_BRANCHES ?? '').split(',').map((branch) => branch.trim()).filter(Boolean)
  return new Set(['main', 'master', 'develop', ...extraBranches].map((branch) => branch.toLowerCase()))
}

export function commandTicketName(command) {
  return createHash('sha256').update(command).digest('hex')
}

export function writeCommandTicket(ticketDirectory, command) {
  mkdirSync(ticketDirectory, { recursive: true })
  writeFileSync(join(ticketDirectory, commandTicketName(command)), '')
}

export function removeStaleTickets(ticketDirectory, nowMs = Date.now()) {
  if (!existsSync(ticketDirectory)) return
  for (const ticketName of readdirSync(ticketDirectory)) {
    const ticketPath = join(ticketDirectory, ticketName)
    try { if (nowMs - statSync(ticketPath).mtimeMs > ticketLifetimeMs) rmSync(ticketPath) } catch { /* already gone */ }
  }
}

function scriptInstructions(workspace, scriptFolderName) {
  return `write the commands to a script in ${join(workspace, scriptFolderName)}/ (a comment on each step saying what ` +
    'it does and what it changes, read-only steps first), tell the user its path, and let them review and run it. ' +
    'Do not try another way to reach the server.'
}

// Through symlinks, also for a file that does not exist yet (as pi's guard does).
function realPath(path) {
  let existingPart = path
  const missingParts = []
  while (!existsSync(existingPart) && dirname(existingPart) !== existingPart) {
    missingParts.unshift(basename(existingPart))
    existingPart = dirname(existingPart)
  }
  try { return join(realpathSync(existingPart), ...missingParts) } catch { return path }
}
const isUnder = (path, directory) => path === directory || path.startsWith(directory + sep)

// dsh's own guard and configuration, which pi's pathRule (pi's paths only) does not know about.
export function dshPathRule(toolName, rawPath, cwd, dshHome) {
  if (toolName !== 'write' && toolName !== 'edit') return undefined
  const path = realPath(resolve(cwd, rawPath.replace(/^~(?=\/|$)/, homeDirectory)))
  const protectedDirectories = ['plugins', 'config', 'scripts', 'harness'].map((name) => realPath(join(stackRoot, name)))
    .concat(['profiles', 'presets-generated', 'guard'].map((name) => realPath(join(dshHome, name))))
  const realDshHome = realPath(dshHome)
  const isDshHomeSetting = dirname(path) === realDshHome && /\.(ya?ml)$/.test(path)
  if (protectedDirectories.some((directory) => isUnder(path, directory)) || isDshHomeSetting) {
    return `${rawPath} is part of dsh's guard or configuration; dsh does not change it. Tell the user what you would change.`
  }
  return undefined
}

function runCheck(file, args, options) {
  return new Promise((resolveCheck) => {
    execFile(file, args, { encoding: 'utf8', timeout: checkTimeoutMs, ...options }, (error, stdout, stderr) => {
      const status = error ? (typeof error.code === 'number' ? error.code : 1) : 0
      resolveCheck({ status, stdout: stdout ?? '', stderr: stderr ?? '' })
    })
  })
}

// One bash command -> { kind: 'allow' | 'deny' | 'ask', ... }. An ask carries the question, the reason given to the
// model on a no, whether the command gets a network ticket on a yes, and the database server to remember on a yes.
// The same decisions as pi-agent/extensions/guard.ts, with the messages naming dsh.
export async function decideBashCommand(command, cwd, context) {
  const { guardRules, paths, acknowledgedServers, workspace, scriptFolderName } = context
  const steps = scriptInstructions(workspace, scriptFolderName)
  const askForScript = "dsh does not access servers without the user's OK: " + steps
  const kind = guardRules.classify(command)
  if (!kind) return { kind: 'allow' }
  const { dir: commandDirectory, w: commandWords } = guardRules.framed(command, cwd)
  if (commandWords && !existsSync(commandDirectory)) return { kind: 'deny', reason: `${commandDirectory} does not exist.` }
  const runAlone = (what) => ({
    kind: 'deny',
    reason: `run ${what} as its own command so the guard can check it: no pipes, chains, redirects, variables or ` +
      'VAR=value prefix (a leading "cd <dir> &&" and a trailing "2>&1" or "| head -N" are fine).',
  })
  switch (kind) {
    case 'dbClient':
      return {
        kind: 'deny',
        reason: 'direct database clients are off in dsh. Use pi-db, for example: ' +
          'pi-db --env-file <repo>/.env --prefix LOCAL_ "select ..."  (Postgres; --kind redis for Redis; pi-db --help). ' +
          "Servers are read-only; a local write needs --write and the user's OK.",
      }
    case 'piDb': {
      if (!commandWords || (commandWords[0] !== 'pi-db' && commandWords[0] !== paths.piDb)) return runAlone('pi-db')
      const check = await runCheck('/usr/bin/python3', ['-I', paths.piDb, '--check', ...commandWords.slice(1)], { cwd: commandDirectory })
      let decision
      try { decision = JSON.parse(check.stdout) } catch {
        return { kind: 'deny', reason: `pi-db could not check this command: ${(check.stderr || check.stdout).slice(0, 300)}` }
      }
      if (!decision.ok) return { kind: 'deny', reason: `pi-db: ${decision.reason}` }
      if (!decision.local) {
        if (acknowledgedServers.has(decision.target)) return { kind: 'allow', grantsNetwork: true }
        return {
          kind: 'ask',
          question: `Database server (read-only): dsh wants to read from ${decision.target}. ` +
            'Read-only (writes are refused), for the rest of this session. Allow?',
          rejectedReason: `the user did not allow reading ${decision.target}. ` + askForScript,
          grantsNetwork: true,
          acknowledgesServer: decision.target,
        }
      }
      if (decision.write) {
        return {
          kind: 'ask',
          question: `Local database write on ${decision.target}: ${commandWords[commandWords.length - 1]}  Run this write?`,
          rejectedReason: 'the user did not approve this write. Show the SQL to the user instead.',
          grantsNetwork: true,
        }
      }
      return { kind: 'allow', grantsNetwork: true }   // pi-db alone, checked: it may read db.json and ~/.pgpass
    }
    case 'gitPush': {
      if (!commandWords || !['git', paths.gitWrapper, '/usr/bin/git', '/opt/homebrew/bin/git'].includes(commandWords[0])) return runAlone('git push')
      const check = await runCheck(paths.gitWrapper, commandWords.slice(1), {
        cwd: commandDirectory, env: { ...process.env, PI_GUARD_CHECK: '1' },
      })
      if (check.status !== 0) {
        return { kind: 'deny', reason: `${(check.stderr || 'push refused').trim().replace(/^pi guard: /, '')} This is a hard rule; do not try another way.` }
      }
      return {
        kind: 'ask',
        question: `git push: ${check.stdout.trim()}  Command: ${command}  Push?`,
        rejectedReason: 'the user did not approve this push. Leave pushing to the user.',
        grantsNetwork: true,
      }
    }
    case 'gitNet': case 'pkgNet': case 'dockerPull':
      if (!commandWords) return runAlone(kind === 'gitNet' ? 'the git command' : 'the install')
      return {
        kind: 'ask',
        question: `Server access (git remote, package registry or image registry): ${command}  Allow it once?`,
        rejectedReason: 'the user did not allow this server access. Ask the user to run it, or ' + steps,
        grantsNetwork: true,
      }
    case 'server': case 'remoteUrl':
      return {
        kind: 'deny',
        reason: `${kind === 'remoteUrl' ? 'this fetches from a remote host' : 'this command reaches a server'}. ` + askForScript,
      }
    case 'gitCommit': {
      const gitOptions = commandWords && basename(commandWords[0]) === 'git' ? commandWords.slice(1, commandWords.indexOf('commit')) : []
      const branch = (await runCheck('/usr/bin/git', [...gitOptions, 'symbolic-ref', '--short', '-q', 'HEAD'], { cwd: commandDirectory })).stdout.trim()
      if (!protectedBranchNames().has(branch.toLowerCase())) return { kind: 'allow' }
      return {
        kind: 'ask',
        question: `Commit on the protected branch ${branch}: ${command}  Commit?`,
        rejectedReason: `the user did not approve a commit on ${branch}. Work on a feature branch (the user creates it).`,
        grantsNetwork: false,
      }
    }
  }
  return { kind: 'allow' }
}

const textOf = (blocks = []) => blocks.filter((block) => block?.type === 'text').map((block) => block.text ?? '').join('\n')

export function apply(ctx, configuration) {
  const paths = resolveGuardPaths(configuration)
  const scriptFolderName = configuration.scriptFolderName || 'agent-scripts'
  const say = (message) => { if (configuration.verbose !== false) process.stderr.write(`[guard] ${message}\n`) }
  const record = (entry) => {
    if (!configuration.logFile) return
    try {
      mkdirSync(dirname(configuration.logFile), { recursive: true })
      appendFileSync(configuration.logFile, JSON.stringify({ time: new Date().toISOString(), ...entry }) + '\n')
    } catch { /* logging never blocks a tool */ }
  }
  removeStaleTickets(paths.ticketDirectory)
  let guardRules
  let loadFailure = ''
  const loading = import(pathToFileURL(paths.guardModule).href)
    .then((module) => { guardRules = module; say(`pi's rules loaded from ${paths.guardModule}`) })
    .catch((error) => { loadFailure = String(error?.message ?? error); say(`pi's rules could not be loaded: ${loadFailure}`) })
  const acknowledgedServersBySession = new Map()   // database servers the user allowed (read-only), per session

  const askUser = async (exec, question) => {
    const approval = ctx.get('approval')
    if (approval === undefined || exec.agent === undefined) return 'unavailable'
    try {
      return await approval.request({ agent: exec.agent, toolName: exec.name, callId: exec.callId, reason: question, signal: exec.signal })
    } catch (error) {
      say(`approval failed: ${error?.message ?? error}`)
      return 'unavailable'
    }
  }

  ctx.on('tools/pre-execute', async (exec, next) => {
    const sessionCwd = exec.agent?.session?.header?.cwd ?? process.cwd()
    const deny = (reason, logged) => { record({ ...logged, decision: 'deny', reason }); say(`deny: ${reason.slice(0, 160)}`); return { kind: 'deny', reason: `guard: ${reason}` } }
    if (['read', 'write', 'edit'].includes(exec.name) && typeof exec.arguments?.file_path === 'string') {
      await loading
      const filePath = exec.arguments.file_path
      const reason = guardRules?.pathRule(exec.name, filePath, sessionCwd) ?? dshPathRule(exec.name, filePath, sessionCwd, paths.dshHome)
      return reason ? deny(reason.replace(/\bpi\b(?= does not)/, 'dsh'), { tool: exec.name, path: filePath }) : next()
    }
    if (exec.name !== 'bash' || typeof exec.arguments?.command !== 'string') return next()
    await loading
    const command = exec.arguments.command
    const logged = { tool: 'bash', command: command.slice(0, 400) }
    if (!guardRules) return deny(`the guard could not load pi's rules (${loadFailure}), so commands are not run. Start dsh with DSH_GUARD=0 to work without the guard.`, logged)
    const workdir = typeof exec.arguments.workdir === 'string' ? resolve(sessionCwd, exec.arguments.workdir) : sessionCwd
    const sessionId = exec.agent?.session?.header?.id ?? ''
    if (!acknowledgedServersBySession.has(sessionId)) acknowledgedServersBySession.set(sessionId, new Set())
    const acknowledgedServers = acknowledgedServersBySession.get(sessionId)
    const decision = await decideBashCommand(command, workdir, {
      guardRules, paths, acknowledgedServers, workspace: sessionCwd, scriptFolderName,
    })
    if (decision.kind === 'deny') return deny(decision.reason, logged)
    if (decision.kind === 'ask') {
      const outcome = await askUser(exec, decision.question)
      record({ ...logged, decision: 'ask', question: decision.question, outcome })
      say(`ask -> ${outcome}: ${command.slice(0, 120)}`)
      if (outcome !== 'allowed-once') {
        const noApprover = outcome === 'unavailable' ? ' (no one to ask: headless, or approvals are off)' : ''
        return { kind: 'deny', reason: `guard: ${decision.rejectedReason}${noApprover}` }
      }
      if (decision.acknowledgesServer) acknowledgedServers.add(decision.acknowledgesServer)
    } else {
      record({ ...logged, decision: 'allow', network: Boolean(decision.grantsNetwork) })
    }
    if (decision.grantsNetwork) writeCommandTicket(paths.ticketDirectory, command)
    return next()
  })

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const downstream = await next()
    if (exec.name !== 'bash') return downstream
    if (!/Operation not permitted|\bEPERM\b/.test(textOf(result?.content))) return downstream
    const sessionCwd = exec.agent?.session?.header?.cwd ?? process.cwd()
    const note = "[guard] dsh's sandbox refused part of this: commands dsh runs cannot reach servers, write outside the " +
      'workspace, change the guard or configuration files, or read credentials. Do not retry another way. If a server ' +
      'is needed, ' + scriptInstructions(sessionCwd, scriptFolderName)
    record({ tool: 'bash', command: String(exec.arguments?.command ?? '').slice(0, 400), decision: 'sandbox-refused-note' })
    const extra = createUserMessage({ content: [{ type: 'text', text: note }], source: SOURCE })
    return { ...downstream, additionalContexts: [extra, ...(downstream?.additionalContexts ?? [])] }
  })
}
