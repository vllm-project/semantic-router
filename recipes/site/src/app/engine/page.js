import { loadContent } from "@/lib/content";
import { engineCatalog } from "@/lib/catalog";
import { EngineCatalog } from "@/components/EngineCatalog";
import { ModeSwitch } from "@/components/ModeSwitch";

export const metadata = {
  title: "Engine mode",
  description: "Serve a vLLM-SR decision model on its own, with ready-made System One question sets.",
};

export default function EnginePage() {
  return (
    <main className="max-w-[1480px] mx-auto px-4 sm:px-6 py-8">
      <header className="mb-6 space-y-3">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">Engine mode</h1>
        <p className="text-sm text-muted-foreground max-w-3xl">
          Serve only a decision model: <code className="font-mono text-[12px] bg-muted px-1 py-0.5 rounded">vllm-sr serve &lt;model&gt; -e</code> answers
          typed System One questions (choice, yes or no, score, spans) about text, images and video, with a probability for every
          option, and needs no credentials. Any gateway can call it for the judgments below.
        </p>
        <ModeSwitch current="engine" />
      </header>
      <EngineCatalog catalog={engineCatalog(loadContent())} />
    </main>
  );
}
