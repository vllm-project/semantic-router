// Temporary: what a hosted runner looks like in the first minutes of a recipe preview (#9825). Every sample is
// uploaded at once as an artifact of its own, because a lost runner keeps no log.
import { execSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { DefaultArtifactClient } from "@actions/artifact";

const client = new DefaultArtifactClient();
const shard = process.env.SHARD;
const began = Date.now();
const lines = [];

function sh(command) {
  try {
    return execSync(command, { timeout: 4000, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
  } catch {
    return "?";
  }
}

const pressure = (name) => readFileSync(`/proc/pressure/${name}`, "utf8").match(/avg10=([\d.]+)/)?.[1] ?? "?";

function sample() {
  const memory = Object.fromEntries(
    readFileSync("/proc/meminfo", "utf8").split("\n").filter(Boolean).map((line) => {
      const [name, value] = line.split(/:\s+/);
      return [name, Math.round(parseInt(value, 10) / 1024)];
    }),
  );
  const at = ((Date.now() - began) / 1000).toFixed(0);
  lines.push(
    `${at}s available=${memory.MemAvailable} free=${memory.MemFree} dirty=${memory.Dirty} writeback=${memory.Writeback}` +
      ` swapped=${memory.SwapTotal - memory.SwapFree} (${sh("awk 'NR>1{print $1\":\"int($4/1024)}' /proc/swaps | tr '\\n' ' '")})` +
      ` pressure=${pressure("cpu")}/${pressure("memory")}/${pressure("io")}` +
      ` load=${readFileSync("/proc/loadavg", "utf8").split(" ")[0]} disk=${sh("df --output=avail -m / | tail -1").trim()}` +
      ` agent=${sh("ps -C Runner.Worker,Runner.Listener -o stat=,rss= | tr '\\n' ';'")}`,
  );
  const kernel = sh("sudo dmesg --since '20 seconds ago' 2>/dev/null | grep -vE 'veth|docker|br-' | tail -8");
  if (kernel && kernel !== "?") lines.push(`  ${kernel}`);
}

lines.push(sh("cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name | tr '\\n' ' '"));
lines.push(sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|MHz'"));
lines.push(sh("sudo dmsetup table; sudo dmsetup status; findmnt -no SOURCE,FSTYPE -T /mnt"));
lines.push(sh("uname -r; swapon --show; lsblk -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL; ip -4 -br addr"));
let sent = 0;
for (let n = 0; n < 72; n += 1) {
  sample();
  if (n % 3 === 2) {
    const file = `/tmp/first-minutes-${n}.txt`;
    writeFileSync(file, `${lines.join("\n")}\n`);
    // Not awaited: a slow upload must not hold up the next sample.
    client.uploadArtifact(`first-minutes-${shard}-${String(n).padStart(2, "0")}`, [file], "/tmp", { retentionDays: 3 })
      .then(() => { sent += 1; }, (error) => lines.push(`  upload failed: ${String(error).slice(0, 120)} (${sent} sent)`));
  }
  await new Promise((resolve) => { setTimeout(resolve, 5000); });
}
