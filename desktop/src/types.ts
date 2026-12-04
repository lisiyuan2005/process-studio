export type ProcessType = "deposit" | "etch" | "cmp" | "no_geometry" | "oxidation" | "flip";
export type MaskSource = "none" | "quick_sketch" | "gds";
export type MaskKeep = "inside" | "outside";
/**
 * `clean` is a current result, `stale` a stored result that is no longer
 * current, `dirty` a step that has never run and has nothing stored.
 */
export type StepStatus = "clean" | "stale" | "dirty" | "running" | "failed";
export type ParameterValue = string | number | boolean | null | number[];

export interface GridDefinition {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  zMin: number;
  zMax: number;
  nx: number;
  ny: number;
  nz: number;
  /** Node spacing in micrometres, reported by the worker. */
  spacingUm: number;
  nodeCount: number;
}

/** The project window in micrometres. The wafer surface is z = 0 inside it. */
export interface WindowBounds {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  zMin: number;
  zMax: number;
}

export interface GridEstimate {
  spacingNm: number;
  shape: [number, number, number];
  nodeCount: number;
  /** Bytes for the saved state: one double-precision field per material. */
  stateBytes: number;
  /** Bytes to run comfortably, including solver temporaries. */
  recommendedBytes: number;
}

export interface GridPlan {
  kernel: string;
  /** "grid" when the spacing is the lattice, otherwise a plain resolution. */
  spacingRole: SpacingRole;
  grid: GridDefinition;
  /** A kernel without a field reports only the spacing it would work at. */
  estimate: GridEstimate | { spacingNm: number; spacingXyNm: number; nodeCount?: number };
  maximumNodes: number | null;
  withinLimit: boolean;
  unchanged: boolean;
}

export type SpacingRole = "grid" | "conformal_resolution" | "voxel";

/** One simulation core a project can be built on. */
export interface KernelDescription {
  id: string;
  name: string;
  version: string;
  summary: string;
  processTypes: ProcessType[];
  maskSources: MaskSource[];
  depositionModes: string[];
  /** Accepted directional_fraction values, empty when any value works. */
  directionalFractions: number[];
  surfaces: boolean;
  spacingRole: SpacingRole;
  spacingPresetsNm: number[];
  maximumNodes: number | null;
}

export interface MaterialDefinition {
  id: string;
  name: string;
  category: string;
  color: string;
  opacity: number;
}

export interface MaterialResponse {
  material: string;
  rateUmPerMin: number;
  stopLayer: boolean;
}

/** A machine or bench a step runs on; `group` is a path such as "Etch/Dry". */
export interface ToolDefinition {
  id: string;
  name: string;
  group: string;
  notes: string;
  /** The recipes loaded on this machine, by the names the lab uses. */
  recipes?: string[];
}

export interface Recipe {
  id: string;
  name: string;
  processType: ProcessType;
  tool: string;
  /** Where the recipe sits below its process type, e.g. "ALD/Oxides"; empty for the type itself. */
  group: string;
  outputMaterial: string | null;
  parameters: Record<string, ParameterValue>;
  /** What the tool is set to; null means the same as `parameters`. */
  experimentParameters?: Record<string, ParameterValue> | null;
  materialResponses: Record<string, MaterialResponse>;
}

/**
 * A block of steps repeated N times. Every iteration is a real step in the
 * flow (each with its own result), tagged with the loop and its 0-based
 * iteration; the editor keeps the iterations identical.
 */
export interface StepLoop {
  id: string;
  name: string;
  repeat: number;
  iteration: number;
}

export interface ProcessStep {
  id: string;
  name: string;
  processType: ProcessType;
  tool: string;
  outputMaterial: string | null;
  parameters: Record<string, ParameterValue>;
  /**
   * What the tool is set to, when that is not what the kernel is asked to
   * build. Null (or absent) means the two are the same, which is the usual
   * case. A kernel never reads it and a digest never covers it, so writing
   * down what the machine did cannot make a result stale.
   */
  experimentParameters?: Record<string, ParameterValue> | null;
  materialResponses: Record<string, MaterialResponse>;
  maskSource: MaskSource;
  layer: number | null;
  datatype: number | null;
  keep: MaskKeep;
  enabled: boolean;
  /** The loop the step belongs to; absent or null when it stands alone. */
  loop?: StepLoop | null;
}

export interface FlowBranch {
  id: string;
  name: string;
  parentBranchId: string | null;
  parentStepId: string | null;
  steps: ProcessStep[];
}

export interface ProjectSummary {
  id: string;
  name: string;
  grid: GridDefinition;
  gdsPath: string | null;
  activeBranchId: string | null;
  /** The kernel the flow runs on now; switched like the film model, each keeping its results. */
  kernel: string;
  /** The slab kernel's resolution (its walk step), in micrometres. */
  resolutionUm: number | null;
  /** The OpenVDB kernel's voxel edge, in micrometres; null is its default. */
  voxelUm?: number | null;
  /** The slab kernel's XY arc sagitta when it differs from the z step; null follows it. */
  resolutionXyUm: number | null;
  sectionLines: SectionLine[];
  /**
   * How the slab kernel shapes films: "detailed" (rounded, sampled at the
   * resolution) or "simplified" (square corners, much faster). Results of
   * both are stored side by side.
   */
  fidelity?: Fidelity;
  /**
   * The experiment record: what was done in the lab, a flow of its own that
   * is never run (see domain/experiment). Null until a project has one.
   */
  experimentSteps?: ProcessStep[] | null;
}

export type Fidelity = "detailed" | "simplified";

export interface SketchShape {
  kind: "rectangle" | "circle" | "polygon" | "path";
  operation: "merge" | "subtract" | "intersect";
  parameters: Record<string, unknown>;
  array: [number, number, number, number];
}

export interface QuickSketch {
  id: string;
  name: string;
  shapes: SketchShape[];
}

export interface WorkspaceDocument {
  root: string;
  project: ProjectSummary;
  branches: FlowBranch[];
  recipes: Recipe[];
  materials: MaterialDefinition[];
  tools: ToolDefinition[];
  sketches: QuickSketch[];
  /** Step status per branch id, as computed from stored snapshot digests. */
  stepStatuses: Record<string, Record<string, StepStatus>>;
  /**
   * Library entries the user deleted since the last save, by id. The
   * library is shared by every project, so only these are deleted there:
   * an entry a document merely lacks is left alone.
   */
  deleted?: Partial<Record<LibraryKind, string[]>>;
}

export type LibraryKind = "materials" | "tools" | "recipes";
export type FlowExportFormat = "xlsx" | "csv" | "json" | "yaml";

/** The newest published release, compared with this build. */
/** One release on one channel, against this build. */
export interface ReleaseInfo {
  version: string;
  /** "beta" for a GitHub pre-release. */
  channel: "stable" | "beta";
  /** It comes after this build (a beta before its release; 0.9.x before 0.1.0). */
  available: boolean;
  /** It is this very build. Any other can be installed, newer or not. */
  installed: boolean;
  releaseUrl: string;
  publishedAt: string | null;
  notes: string;
  /** The download for this platform and edition, when the release carries one. */
  asset: { name: string; url: string; sizeBytes: number } | null;
  /** For a stable release: the beta it was promoted from, built from the same commit. */
  basedOn: string | null;
}

/** The newest stable release and the newest beta. */
export interface UpdateInfo {
  currentVersion: string;
  currentChannel: "stable" | "beta";
  stable: ReleaseInfo | null;
  beta: ReleaseInfo | null;
  /** What the updater logged the last time it ran, when it has. */
  lastUpdate?: { log: string; when: string; ok: boolean; failed: boolean; problems: string[] } | null;
}

/** One command line run inside the worker, as the CLI would have run it. */
export interface CliResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  /** The workspace as it stands after the command, when it still is one. */
  document?: WorkspaceDocument;
}

export interface RunResult {
  branchId: string;
  executedStepIds: string[];
  cachedStepIds: string[];
  elapsedMs: number;
  materials: string[];
  stepStatuses: Record<string, StepStatus>;
}

export interface WorkerEvent {
  kind: "progress" | "log";
  /** The request this event belongs to, when the worker was answering one. */
  requestId?: string;
  stepId?: string;
  message: string;
  completed?: number;
  total?: number;
}

export interface SurfacePayload {
  material: string;
  color: string;
  /** Base64 little-endian Float32Array, three components per vertex. */
  positions: string;
  /** Empty when the kernel sends flat geometry: the viewer then shades each face on its own. */
  normals: string;
  shading?: "flat" | "smooth";
  /** Base64 little-endian Uint32Array, three indices per triangle. */
  indices: string;
  /** Base64 Uint8Array, one flag per triangle: 1 where the face lies against another material. */
  interfaceFaces?: string;
  /** Base64 Uint8Array, one entry per triangle: the index in `neighbourMaterials` of the material the face lies against, 255 for none. */
  neighbourFaces?: string;
  neighbourMaterials?: string[];
  vertexCount: number;
  triangleCount: number;
}

export interface SurfaceDocument {
  interpolation: number;
  /** Absent when the kernel's geometry is exact rather than sampled. */
  sampledSpacingUm?: number;
  /** True when the surfaces are the geometry itself, not an isosurface. */
  exact?: boolean;
  /** Which triangulator built these meshes; absent from other kernels. */
  triangulation?: Triangulation;
  /** True when the faces against other materials are in here as well. */
  buried?: boolean;
  bounds: {
    xMin: number;
    xMax: number;
    yMin: number;
    yMax: number;
    zMin: number;
    zMax: number;
  };
  surfaces: SurfacePayload[];
}

export interface ImageExtent {
  horizontalMin: number;
  horizontalMax: number;
  verticalMin: number;
  verticalMax: number;
}

/** The AA–BB line of a free section: two points in micrometres. */
/** A named AA–BB cut, saved with the project; points are in micrometres. */
export interface SectionLine {
  id: string;
  name: string;
  start: [number, number];
  end: [number, number];
}

export type SectionAxis = "x" | "y" | "line";

/** One material's region (or step lines) as loops in the picture's frame. */
export interface VectorShape {
  material: string;
  color: string;
  /** Base64 float32 (x, y) pairs, x to the right and y down, in picture units. */
  points: string;
  /** Base64 int32: where each loop (or line) starts in `points`. */
  starts: string;
}

/** A picture as outlines: filled even-odd in order, then the lines on top. */
export interface VectorPicture {
  width: number;
  height: number;
  shapes: VectorShape[];
  lines: VectorShape[];
}

export interface SectionDocument {
  /** Base64 PNG of the cut, already flipped so row zero is the top; empty when `vector` is sent. */
  image: string;
  vector?: VectorPicture;
  axis: SectionAxis;
  position: number;
  index: number;
  interpolation: number;
  sampledSpacingUm: number;
  width: number;
  height: number;
  /** "s" is distance along the AA–BB line. */
  horizontalAxis: "x" | "y" | "s";
  extent: ImageExtent;
  /** Empty for a line cut, which has no slider. */
  positions: number[];
  line?: SectionLine;
  exact?: boolean;
  /** The materials this step's result holds: what the legend lists. */
  materials?: string[];
}

/** Where a sketch exposes the wafer, drawn by the worker over the project window. */
export interface MaskPreview {
  image: string;
  width: number;
  height: number;
  exposedFraction: number;
  extent: ImageExtent;
}

/**
 * How the slab kernel's display mesh is triangulated. The two describe the
 * same solid -- same vertices, same triangle count, same area and volume --
 * and differ only in which diagonals cut a flat cap, so this compares them
 * rather than changing an answer. Ear clipping is the default and is about
 * thirty times faster over a cap with a hole array.
 */
export type Triangulation = "ears" | "delaunay";

export interface TopViewDocument {
  image: string;
  vector?: VectorPicture;
  width: number;
  height: number;
  extent: ImageExtent;
  exact?: boolean;
  /** The materials this step's result holds, hidden ones included: what the legend lists. */
  materials?: string[];
}

export interface GdsLayer {
  layer: number;
  datatype: number;
}

export interface GdsImportResult {
  fileName: string;
  path: string;
  layers: GdsLayer[];
  document: WorkspaceDocument;
}

/** One column of the exported flow table. */
export interface FlowColumn {
  id: string;
  label: string;
}

export interface WorkerCapabilities {
  workerVersion: string;
  protocolVersion: number;
  processTypes: ProcessType[];
  maskSources: MaskSource[];
  sketch: { shapes: string[]; operations: string[] };
  kernels: KernelDescription[];
  /** Kernels this build knows of but cannot run, and why. */
  unavailableKernels?: { id: string; name: string; reason: string }[];
  defaultKernel: string;
  /** The columns a flow table can be exported with, in table order. */
  flowColumns?: FlowColumn[];
  /** "full" when the build ships every kernel it knows of. */
  buildVariant?: string;
  rendering: { surfaces: boolean; maximumInterpolation: number };
  limits: { interpolationIsDisplayOnly: boolean; calibrated: boolean };
  /** How to run this same worker as the command-line tool: the program and its leading arguments. */
  cli?: { command: string[]; packaged: boolean };
}

/** What a user says about a problem: what went wrong and where. */
export interface ProblemReport {
  description: string;
  /** The flow they were looking at. */
  flow: "simulation" | "experiment";
  /** The steps they marked, in that flow. */
  stepIds: string[];
}

export interface ReportResult {
  /** Where the zip was written. */
  path: string;
  files: string[];
  /** The marked steps as the worker found them, numbered in their flow. */
  markedSteps: { index: number; id: string; name: string; type: string; loop: StepLoop | null; status?: string }[];
}

/** Bytes per kind of thing a workspace holds on disk. */
export interface WorkspaceStorage {
  /** Results of the film model the project is set to. */
  results: number;
  /** Results of the other film model, kept for switching back. */
  otherFidelity: number;
  /** Results of a film model there no longer is. */
  retired: number;
  /** 3D meshes kept beside results; built again when a 3D view is opened. */
  meshes: number;
  /** Files no stored result owns. */
  leftovers: number;
  layouts: number;
  unusedLayouts: number;
  database: number;
  total: number;
  counts: { results: number; otherFidelity: number; meshes: number; leftovers: number; unusedLayouts: number };
  fidelity: string;
}

export interface TidyResult {
  before: WorkspaceStorage;
  after: WorkspaceStorage;
  freed: number;
}
