// Icons for the recipes, in the search (lucide, ISC).
import { BookOpen, Briefcase, CircuitBoard, Code, LifeBuoy, Megaphone, Puzzle, Route, ShieldCheck, Workflow } from "lucide-react";

const RECIPE_ICONS = {
  "software-engineering": Code,
  "hardware-engineering": CircuitBoard,
  research: BookOpen,
  business: Briefcase,
  "information-technology": LifeBuoy,
  operations: Workflow,
  "sales-marketing": Megaphone,
  solutions: Puzzle,
  "private-assistant": ShieldCheck,
};

export function recipeIcon(id) {
  return RECIPE_ICONS[id] || Route;
}
