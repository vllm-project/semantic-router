// Whether a decision model runs on a piece of hardware, in three states a reader can tell apart:
//   verified     the model claims the hardware (its platform verified, the hardware in
//                serving.<platform>.validated_on or no list) and one of its records names it;
//   unverified   a build exists for the platform and the model fits, but no record names it;
//   unsupported  no build for the platform, or more memory than one GPU of the node has.

export const STATES = {
  verified: { label: "Verified", hint: "Reference answers recorded on this hardware" },
  unverified: { label: "Not yet verified", hint: "Runs here, nothing recorded yet" },
  unsupported: { label: "Not supported", hint: "Doesn't run here" },
};

const GIB = 1024 ** 3 / 1e9;
const PLATFORM_WORDS = { cpu: "CPU", amd: "AMD Instinct", nvidia: "NVIDIA" };

// The record that names this hardware, which a verified state needs and links.
export function recordFor(dm, hwId) {
  return (dm?.records || []).find((r) => Array.isArray(r.hardware) && r.hardware.includes(hwId)) || null;
}

function listOf(names) {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0] || "";
}

// hardware (optional) is the taxonomy's map, for the display names of the validated hardware.
export function hardwareState(dm, hw, hardware = {}) {
  if (!dm || !hw) return { state: "unverified" };
  const platform = hw.platform;
  const serving = dm.serving?.[platform];
  const where = PLATFORM_WORDS[platform] || hw.brand || hw.displayName;
  if (!platform || !serving) {
    return { state: "unsupported", reason: `No ${dm.title} build for ${where}` };
  }
  const needGb = (dm.memoryGib || 0) * GIB;
  if (platform !== "cpu" && dm.memoryGib && hw.perGpuGb && needGb > hw.perGpuGb) {
    return { state: "unsupported", reason: `Needs ${dm.memoryGib} GiB per GPU; one ${hw.displayName} has ${hw.perGpuGb} GB` };
  }
  const record = recordFor(dm, hw.id);
  const validatedOn = serving.validatedOn || [];
  const claimed = dm.platforms?.[platform] === "verified" && (validatedOn.length === 0 || validatedOn.includes(hw.id));
  if (claimed && record) return { state: "verified", record };
  const recorded = Object.values(hardware).filter((h) => h.platform === platform && recordFor(dm, h.id)).map((h) => h.displayName);
  return {
    state: "unverified",
    reason: recorded.length ? `Recorded on ${listOf(recorded)}, not yet on ${hw.displayName}` : `No record on ${where} yet`,
  };
}
