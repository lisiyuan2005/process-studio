import { ArrowRight, Boxes, Clock3, Download, FileArchive, FolderOpen, Layers3, Lock, Plus, RefreshCw, X } from "lucide-react";
import { useEffect, useState } from "react";
import type { RecentWorkspace } from "../domain/recent";
import type { KernelDescription, ReleaseInfo, UpdateInfo } from "../types";

function megabytes(bytes: number): string {
  return `${(bytes / 1_048_576).toFixed(bytes >= 104_857_600 ? 0 : 1)} MB`;
}

/** The newest stable release and the newest beta, unless one is this build:
 * either can be installed, so a stable user can try the beta and go back. */
function offers(info: UpdateInfo): ReleaseInfo[] {
  return [info.stable, info.beta].filter((item): item is ReleaseInfo => !!item && !item.installed);
}

function channelName(release: ReleaseInfo): string {
  return release.channel === "beta" ? "Beta" : "Stable";
}

/** The version line of the home page: this build, and whether GitHub has a newer stable release or beta. */
function UpdateCheck({
  version,
  onCheck,
  onInstall,
  installProgress,
  onOpenUrl,
}: {
  version: string;
  onCheck: () => Promise<UpdateInfo>;
  /** Download, unpack and hand over to the updater; the app quits when it resolves. */
  onInstall: (url: string) => Promise<void>;
  /** The worker's latest word on a running install, or undefined. */
  installProgress?: string;
  onOpenUrl: (url: string) => Promise<void>;
}) {
  const [state, setState] = useState<
    | { kind: "idle" }
    | { kind: "checking" }
    | { kind: "done"; info: UpdateInfo }
    | { kind: "installing"; release: ReleaseInfo }
    | { kind: "failed"; message: string }
  >({ kind: "idle" });
  const install = async (release: ReleaseInfo) => {
    if (!release.asset) return;
    setState({ kind: "installing", release });
    try {
      await onInstall(release.asset.url);
    } catch (reason) {
      setState({ kind: "failed", message: reason instanceof Error ? reason.message : String(reason) });
    }
  };
  const check = async () => {
    setState({ kind: "checking" });
    try {
      setState({ kind: "done", info: await onCheck() });
    } catch (reason) {
      setState({ kind: "failed", message: reason instanceof Error ? reason.message : String(reason) });
    }
  };
  const available = state.kind === "done" ? offers(state.info) : [];
  const anyNewer = available.some((release) => release.available);
  const latest =
    state.kind === "done"
      ? [state.info.stable && `stable ${state.info.stable.version}`, state.info.beta && `beta ${state.info.beta.version}`]
          .filter(Boolean)
          .join(" · ")
      : "";
  // The updater works after the application has quit, so a failure of it is
  // only ever seen here, the next time the panel asks.
  const lastUpdate = state.kind === "done" ? state.info.lastUpdate : undefined;
  return (
    <div className="update-check">
      <span className="version-tag" title="This build">{version}</span>
      {lastUpdate?.failed && (
        <span
          className="update-news update-failed"
          title={[...lastUpdate.problems, `Log: ${lastUpdate.log}`].join("\n")}
        >
          The last update ({lastUpdate.when}) could not replace the application:{" "}
          {lastUpdate.problems.find((line) => !line.startsWith("FAILED")) ?? lastUpdate.problems[0] ?? "see the log"}.
          Its log is {lastUpdate.log}.
        </span>
      )}
      {state.kind === "installing" ? (
        <span className="update-news">
          <RefreshCw size={11} className="spin" /> {channelName(state.release)} {state.release.version}:{" "}
          {installProgress ?? "Installing…"} · the application restarts when it is done
        </span>
      ) : available.length ? (
        <div className="update-offers">
          {!anyNewer && <span className="update-news muted">This build is the newest; you can switch:</span>}
          {available.map((release) => (
            <div key={release.channel} className="update-offer">
              <span className={`channel-tag channel-${release.channel}`}>{channelName(release)}</span>
              <span className="update-news">
                {release.version}
                {release.available ? " is available" : " (older than this build)"}
                {release.basedOn ? ` · promoted from ${release.basedOn}` : ""}
                {release.asset ? "" : " (no download for this platform; see the release page)"}
              </span>
              {release.asset && (
                <button
                  type="button"
                  className="update-button"
                  title={`Download ${release.asset.name} (${megabytes(release.asset.sizeBytes)}), replace this installation and restart`}
                  onClick={() => void install(release)}
                >
                  <Download size={12} />
                  {release.channel === "beta" ? "Install beta" : release.available ? "Update now" : "Install stable"} (
                  {megabytes(release.asset.sizeBytes)})
                </button>
              )}
              {release.asset && (
                <button
                  type="button"
                  className="update-link"
                  title="Download the archive with the browser instead"
                  onClick={() => void onOpenUrl(release.asset!.url)}
                >
                  Download only
                </button>
              )}
              <button type="button" className="update-link" onClick={() => void onOpenUrl(release.releaseUrl)}>
                Release notes
              </button>
            </div>
          ))}
        </div>
      ) : (
        <>
          {state.kind === "done" && (
            <span className="update-news muted" title={latest ? `Newest: ${latest}` : undefined}>
              Up to date{latest ? ` (${latest})` : ""}
            </span>
          )}
          {state.kind === "failed" && (
            <span className="update-news muted" title={state.message}>
              Could not check: {state.message}
            </span>
          )}
          <button
            type="button"
            className="update-link"
            disabled={state.kind === "checking"}
            title="Ask GitHub for the newest stable release and the newest beta"
            onClick={() => void check()}
          >
            <RefreshCw size={11} className={state.kind === "checking" ? "spin" : ""} />
            {state.kind === "checking" ? "Checking…" : "Check for updates"}
          </button>
        </>
      )}
    </div>
  );
}

interface ProjectHomeProps {
  runtime: "tauri" | "browser";
  busy: boolean;
  error?: string;
  kernels: KernelDescription[];
  /** Kernels this build knows of but cannot run, shown with the reason. */
  unavailableKernels?: { id: string; name: string; reason: string }[];
  defaultKernel: string;
  recent: RecentWorkspace[];
  onCreate: (name: string, kernel: string) => void;
  onOpen: () => void;
  /** Unpack a project zip into a new folder and open it. */
  onOpenZip: () => void;
  onOpenRecent: (root: string) => void;
  onForgetRecent: (root: string) => void;
  /** The worker's version, which is the application's. */
  version?: string;
  onCheckUpdate: () => Promise<UpdateInfo>;
  onInstallUpdate: (url: string) => Promise<void>;
  installProgress?: string;
  onOpenUrl: (url: string) => Promise<void>;
}

export function ProjectHome({
  runtime,
  busy,
  error,
  kernels,
  unavailableKernels = [],
  defaultKernel,
  recent,
  onCreate,
  onOpen,
  onOpenZip,
  onOpenRecent,
  onForgetRecent,
  version,
  onCheckUpdate,
  onInstallUpdate,
  installProgress,
  onOpenUrl,
}: ProjectHomeProps) {
  const [name, setName] = useState("Process Studio Project");
  const [kernel, setKernel] = useState(defaultKernel);

  // The kernel list arrives from the worker, so the default may land later.
  useEffect(() => setKernel(defaultKernel), [defaultKernel]);
  const chosen = kernels.find((item) => item.id === kernel);

  return (
    <div className="home-shell">
      <header className="home-header">
        <div className="brand-mark">
          <Layers3 size={21} />
        </div>
        <span>Process Studio</span>
        <UpdateCheck
          version={version ?? "—"}
          onCheck={onCheckUpdate}
          onInstall={onInstallUpdate}
          installProgress={installProgress}
          onOpenUrl={onOpenUrl}
        />
      </header>

      <main className="home-main">
        <section className="home-intro">
          <span className="eyebrow">3D PROCESS FLOW WORKBENCH</span>
          <h1>
            Run the flow.
            <br />
            Inspect every step.
          </h1>
          <p>
            Level-set etch, conformal and directional deposition, and ideal CMP over a shared 3D
            material state. Each step keeps its own snapshot, so an edit replays only what changed.
          </p>
          <div className="feature-row">
            <span>
              <Boxes size={14} />
              Multi-material level sets
            </span>
            <span>
              <Layers3 size={14} />
              Per-step snapshots
            </span>
          </div>
        </section>

        <section className="home-card">
          <div className="home-card-heading">
            <span className="card-icon">
              <Plus size={18} />
            </span>
            <div>
              <h2>New workspace</h2>
              <p>Creates a directory holding the project database and its snapshots.</p>
            </div>
          </div>
          <label className="home-field">
            <span>Workspace name</span>
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && name.trim() && !busy) onCreate(name.trim(), kernel);
              }}
            />
          </label>

          {kernels.length === 1 && (
            <p className="kernel-lock">
              <Lock size={12} />
              Every workspace runs on the {kernels[0].name} kernel. A project made with the
              level-set kernel, which this no longer ships, opens in Process Studio 0.9.8.
              {unavailableKernels.map((item) => (
                <span key={item.id} className="kernel-missing">
                  {" "}
                  {item.name} is not available in this build: {item.reason}.
                </span>
              ))}
            </p>
          )}

          {kernels.length > 1 && (
            <div className="kernel-choice">
              <span className="section-label">SIMULATION KERNEL</span>
              {kernels.map((item) => (
                <label key={item.id} className={item.id === kernel ? "kernel-card active" : "kernel-card"}>
                  <input
                    type="radio"
                    name="kernel"
                    value={item.id}
                    checked={item.id === kernel}
                    onChange={() => setKernel(item.id)}
                  />
                  <span className="kernel-name">
                    {item.name}
                    <em>{item.version}</em>
                  </span>
                  <span className="kernel-summary">{item.summary}</span>
                </label>
              ))}
              {unavailableKernels.map((item) => (
                <div key={item.id} className="kernel-card unavailable" aria-disabled="true">
                  <span className="kernel-name">{item.name}</span>
                  <span className="kernel-summary">Not available in this build: {item.reason}.</span>
                </div>
              ))}
              <p className="kernel-lock">
                <Lock size={12} />
                This is only where the project starts: the kernel can be switched at any time
                in the top bar, like the film model. Each kernel&apos;s results are kept, so
                switching back shows what was computed before.
              </p>
            </div>
          )}

          <button
            type="button"
            className="primary-button home-primary"
            disabled={busy || !name.trim() || (kernels.length > 0 && !chosen)}
            onClick={() => onCreate(name.trim(), kernel)}
          >
            Create workspace <ArrowRight size={15} />
          </button>
          <div className="home-divider">
            <span>or</span>
          </div>
          <button type="button" className="open-button" disabled={busy} onClick={onOpen}>
            <FolderOpen size={16} />
            Open existing workspace
          </button>
          <button type="button" className="open-button" disabled={busy} onClick={onOpenZip}>
            <FileArchive size={16} />
            Open a project zip
          </button>
          {recent.length > 0 && (
            <div className="recent-list">
              <span className="section-label">RECENT</span>
              {recent.map((item) => (
                <div key={item.root} className="recent-row">
                  <button
                    type="button"
                    className="recent-open"
                    disabled={busy}
                    title={item.root}
                    onClick={() => onOpenRecent(item.root)}
                  >
                    <Clock3 size={13} />
                    <span className="recent-name">{item.name}</span>
                    <span className="recent-root">{item.root}</span>
                  </button>
                  <button
                    type="button"
                    className="recent-forget"
                    aria-label={`Forget ${item.name}`}
                    title="Remove from this list"
                    onClick={() => onForgetRecent(item.root)}
                  >
                    <X size={12} />
                  </button>
                </div>
              ))}
            </div>
          )}
          {error && <p className="home-error">{error}</p>}
          {runtime === "browser" && (
            <p className="browser-note">
              This browser preview shows the interface with one fixed document. It has no process
              kernel, so runs and views need the desktop shell.
            </p>
          )}
        </section>
      </main>
    </div>
  );
}
