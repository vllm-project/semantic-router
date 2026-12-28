import { loadContent } from "@/lib/content";
import { engineCatalog } from "@/lib/catalog";
import { EngineHub } from "@/components/EngineHub";

export const metadata = {
  title: "Engine mode",
  description: "Serve an open decision model on its own: labels, scores and spans for any app or gateway.",
};

export default function EnginePage() {
  return (
    <main className="wrap pb-24 pt-14 sm:pt-20 lg:pb-32">
      <div className="grid items-end gap-x-16 gap-y-7 xl:grid-cols-[minmax(0,1fr)_25rem]">
        <h1 className="text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-display">
          Decisions from<br />one open model.
        </h1>
        <p className="text-balance text-lead text-muted-foreground xl:pb-2.5">Labels, scores and spans for any app or gateway, with no credentials.</p>
      </div>
      <EngineHub catalog={engineCatalog(loadContent())} />
    </main>
  );
}
