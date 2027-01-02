"use client";
// Three commands in one block: install, start a recipe, connect an agent. Choosing the agent changes the last.

import { useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Logo } from "@/components/Logo";
import { Command, RunSteps, StepItem, TITLE } from "@/components/ui";
import { startCommands } from "@/lib/router";

export function StartBlock({ recipe, harnesses }) {
  const [id, setId] = useState(harnesses[0].id);
  const harness = harnesses.find((h) => h.id === id);
  const commands = startCommands(recipe, harness);
  return (
    <div className="grid items-start gap-x-16 gap-y-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)]">
      <div>
        <h2 id="start" className={TITLE}>Three commands to start.</h2>
        <p className="mt-5 max-w-md text-lead text-muted-foreground">Then choose its models in the Dashboard, and point your agent at it.</p>
        <ul className="mt-10 grid max-w-md grid-cols-2 gap-1" aria-label="Your agent">
          {harnesses.map((h) => (
            <li key={h.id}>
              <button
                type="button"
                aria-pressed={h.id === id}
                onClick={() => setId(h.id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-colors ${h.id === id ? "bg-muted text-foreground" : "text-muted-foreground hover:text-foreground"}`}
              >
                <Logo id={h.id} size={20} /> {h.title}
              </button>
            </li>
          ))}
        </ul>
      </div>
      <div>
        <RunSteps>
          <StepItem n={1} title="Install"><Command code={commands.install} label="Copy: Install" /></StepItem>
          <StepItem n={2} title={`Start ${recipe.title}`}><Command code={commands.serve} label={`Copy: Start ${recipe.title}`} /></StepItem>
          <StepItem n={3} title={`Connect ${harness.title}`}><Command code={commands.connect} label={`Copy: Connect ${harness.title}`} /></StepItem>
        </RunSteps>
        <p className="mt-10 flex flex-wrap gap-x-8 gap-y-3">
          <Link prefetch={false} href={`/harnesses/${id}/`} className="go">{harness.title} on the Router <ArrowRight size={16} aria-hidden /></Link>
          <Link prefetch={false} href="/harnesses/" className="go">What every agent supports <ArrowRight size={16} aria-hidden /></Link>
        </p>
      </div>
    </div>
  );
}
