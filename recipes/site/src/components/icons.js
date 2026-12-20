import {
  BookOpen, Briefcase, Code, Cpu, LifeBuoy, Megaphone, Puzzle, Route, ShieldCheck, Workflow,
} from "lucide-react";

const RECIPE_ICONS = {
  "software-engineering": Code,
  research: BookOpen,
  business: Briefcase,
  hardware: Cpu,
  it: LifeBuoy,
  operations: Workflow,
  "sales-marketing": Megaphone,
  solutions: Puzzle,
  "hybrid-ai": ShieldCheck,
};

export function recipeIcon(id) {
  return RECIPE_ICONS[id] || Route;
}
