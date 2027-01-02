"use client";

import { useEffect, useState } from "react";
import { Monitor, Moon, Sun } from "lucide-react";
import { THEME_KEY } from "@/lib/site";

const NEXT = { system: "dark", dark: "light", light: "system" };
const ICONS = { system: Monitor, dark: Moon, light: Sun };
const NAMES = { system: "the system's theme", dark: "the dark theme", light: "the light theme" };

function apply(choice) {
  const dark = choice === "dark" || (choice === "system" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark);
}

// Cycles the system's theme, dark and light; the choice is kept in this browser.
export function ThemeToggle() {
  const [choice, setChoice] = useState("system");
  useEffect(() => {
    let stored = null;
    try {
      stored = localStorage.getItem(THEME_KEY);
    } catch {}
    setChoice(stored === "dark" || stored === "light" ? stored : "system");
  }, []);
  useEffect(() => {
    if (choice !== "system") return undefined;
    const media = matchMedia("(prefers-color-scheme: dark)");
    const follow = () => apply("system");
    media.addEventListener("change", follow);
    return () => media.removeEventListener("change", follow);
  }, [choice]);
  const toggle = () => {
    const next = NEXT[choice];
    try {
      if (next === "system") localStorage.removeItem(THEME_KEY);
      else localStorage.setItem(THEME_KEY, next);
    } catch {}
    apply(next);
    setChoice(next);
  };
  const Icon = ICONS[choice];
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={`Theme: ${NAMES[choice]}. Switch to ${NAMES[NEXT[choice]]}`}
      title={`Theme: ${NAMES[choice]}`}
      className="inline-flex size-10 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
    >
      <Icon size={18} aria-hidden />
    </button>
  );
}
