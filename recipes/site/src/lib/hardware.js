// Whether a decision model runs on a piece of hardware, in three states a reader can tell apart:
//   verified     the model claims the hardware (its platform verified, the hardware in
//                serving.<platform>.validated_on or no list) and one of its records names it;
//   unverified   a build exists for the platform and the model fits, but it isn't verified there;
//   unsupported  no build for the platform, or more memory than one GPU of the node has.
// The records are the claims' evidence in recipes/; the site shows the state, never the records.

export const STATES = {
  verified: { label: "Verified", hint: "Tested on this hardware" },
  unverified: { label: "Not yet verified", hint: "Runs here, not tested on it yet" },
  unsupported: { label: "Not supported", hint: "Doesn't run here" },
};

const GIB = 1024 ** 3 / 1e9;
const PLATFORM_WORDS = { cpu: "CPU", amd: "AMD Instinct", nvidia: "NVIDIA" };

export function platformLabel(hw) {
  return PLATFORM_WORDS[hw?.platform] || hw?.brand || hw?.displayName || "this hardware";
}

function listOf(names) {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0] || "";
}

function fits(dm, hw) {
  return hw.platform === "cpu" || !dm.memoryGib || !hw.perGpuGb || dm.memoryGib * GIB <= hw.perGpuGb;
}

function verifiedOn(dm, hw) {
  const serving = dm.serving?.[hw.platform];
  if (!serving || !fits(dm, hw)) return false;
  const validatedOn = serving.validatedOn || [];
  const claimed = dm.platforms?.[hw.platform] === "verified" && (validatedOn.length === 0 || validatedOn.includes(hw.id));
  return claimed && (dm.testedOn || []).includes(hw.id);
}

// hardware (optional) is the taxonomy's map: the same platform's verified hardware, named when
// this one isn't verified yet.
export function hardwareState(dm, hw, hardware = {}) {
  if (!dm || !hw) return { state: "unverified" };
  const platform = hw.platform;
  const where = platformLabel(hw);
  if (!platform || !dm.serving?.[platform]) {
    return { state: "unsupported", kind: "build", reason: `No ${dm.title || dm.slug || dm.id} build for ${where}` };
  }
  if (!fits(dm, hw)) {
    return { state: "unsupported", kind: "memory", reason: `Needs ${dm.memoryGib} GiB per GPU; one ${hw.displayName} has ${hw.perGpuGb} GB` };
  }
  if (verifiedOn(dm, hw)) return { state: "verified" };
  const elsewhere = Object.values(hardware).filter((h) => h.platform === platform && h.id !== hw.id && verifiedOn(dm, h)).map((h) => h.displayName);
  return elsewhere.length ? { state: "unverified", reason: `Verified on ${listOf(elsewhere)}` } : { state: "unverified" };
}

// Whether a decision model can run on this hardware: a serving entry for the platform and enough
// memory per GPU. Both verified and unverified combinations are eligible; unsupported ones aren't.
export function isHardwareSupported(dm, hw, hardware = {}) {
  return Boolean(dm && hw) && hardwareState(dm, hw, hardware).state !== "unsupported";
}

// Why the model doesn't run on the hardware it can't use, one line per reason: each platform it
// has no build for, and the hardware whose GPUs are too small for it.
export function unsupportedReasons(dm, hardware) {
  const builds = new Set();
  const small = [];
  for (const h of Object.values(hardware)) {
    const s = hardwareState(dm, h);
    if (s.kind === "build") builds.add(s.reason);
    if (s.kind === "memory") small.push(h.displayName);
  }
  return [...builds, ...(small.length ? [`Not supported on ${listOf(small)}: needs ${dm.memoryGib} GiB per GPU`] : [])];
}
