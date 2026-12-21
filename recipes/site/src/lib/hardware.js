// Whether a decision model runs on a piece of hardware, in three states a reader can tell apart:
//   verified     the platform has recorded reference answers and the hardware is one it was
//                validated on (serving.<platform>.validated_on, or every one when it has no list);
//   unverified   a build exists for the platform and the model fits, but nothing is recorded there;
//   unsupported  no build for the platform, or more memory than one GPU of the node has.

export const STATES = {
  verified: { label: "Verified", hint: "Reference answers recorded on this hardware" },
  unverified: { label: "Not yet verified", hint: "Runs here, nothing recorded yet" },
  unsupported: { label: "Not supported", hint: "Doesn't run here" },
};

const GIB = 1024 ** 3 / 1e9;
const PLATFORM_WORDS = { cpu: "CPU", amd: "AMD Instinct", nvidia: "NVIDIA" };

// A record's platforms: what it declares, else what its file name says (cuda-…, rocm-…, cpu-…),
// else every platform (a parity record that covers the family).
export function recordPlatforms(record) {
  if (Array.isArray(record.platforms) && record.platforms.length) return record.platforms;
  const name = String(record.source || "").split("/").pop().toLowerCase();
  if (/(^|-)cuda|nvidia|h100|h200|b200/.test(name)) return ["nvidia"];
  if (/(^|-)rocm|(^|-)amd|mi3\d\d/.test(name)) return ["amd"];
  if (/(^|-)cpu|zentorch/.test(name)) return ["cpu"];
  if (/(^|-)npu|ascend/.test(name)) return [];
  return null;
}

// The record that backs a verified state: one naming this hardware, then one for its platform,
// then a family-wide one.
export function recordFor(dm, platform, hwId) {
  const records = dm?.records || [];
  const named = records.find((r) => Array.isArray(r.hardware) && r.hardware.includes(hwId));
  const onPlatform = records.find((r) => recordPlatforms(r)?.includes(platform));
  const general = records.find((r) => recordPlatforms(r) === null);
  return named || onPlatform || general || null;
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
  const platformVerified = dm.platforms?.[platform] === "verified";
  const validatedOn = serving.validatedOn || [];
  if (platformVerified && (validatedOn.length === 0 || validatedOn.includes(hw.id))) {
    return { state: "verified", record: recordFor(dm, platform, hw.id) };
  }
  return {
    state: "unverified",
    reason: platformVerified
      ? `Recorded on ${listOf(validatedOn.map((id) => hardware[id]?.displayName || id))}, not yet on ${hw.displayName}`
      : `No reference answers recorded on ${where} yet`,
  };
}
