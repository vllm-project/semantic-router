import { loadContent } from "@/lib/content";
import { engineCatalog, modeAnimation } from "@/lib/catalog";
import { EngineHub } from "@/components/EngineHub";
import { ModeSwitch } from "@/components/ModeSwitch";
import { ModeAnimation } from "@/components/ModeAnimation";

export const metadata = {
  title: "Engine mode",
  description: "Serve an open decision model on its own: labels, scores and spans for any app or gateway, with ready-made System One question sets.",
};

export default function EnginePage() {
  const content = loadContent();
  const animation = modeAnimation(content);
  return (
    <main>
      <section className="relative overflow-hidden border-b border-border">
        <div className="hero-glow absolute inset-0 pointer-events-none" aria-hidden />
        <div className="relative max-w-[1480px] mx-auto px-4 sm:px-6 py-10 sm:py-14 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,640px)] lg:items-center">
          <div className="space-y-5">
            <p className="text-[12px] font-semibold uppercase tracking-widest text-accent-text">Engine mode</p>
            <h1 className="text-[34px] sm:text-5xl font-semibold tracking-tight leading-[1.05]">
              Judgments from<br />one open model.
            </h1>
            <p className="text-base sm:text-lg text-muted-foreground">Labels, scores and spans for any app or gateway, with no credentials.</p>
            <ModeSwitch current="engine" />
          </div>
          {animation && <ModeAnimation mode="engine" {...animation} />}
        </div>
      </section>
      <div className="max-w-[1480px] mx-auto px-4 sm:px-6 py-10">
        <EngineHub catalog={engineCatalog(content)} />
      </div>
    </main>
  );
}
