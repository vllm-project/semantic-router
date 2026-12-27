// Icons for the recipes, their categories, the levels and the decision groups (lucide, ISC).
import {
  ArrowUpDown, BookOpen, Briefcase, CircuitBoard, Code, Compass, Crown, Dumbbell, Factory, Feather, Gauge, Hammer,
  Image as ImageIcon, LifeBuoy, Lock, Megaphone, MessageCircleQuestionMark, Puzzle, Route, ScanSearch, Settings2,
  ShieldCheck, Workflow, Wrench, Zap,
} from "lucide-react";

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

const CATEGORY_ICONS = {
  engineering: Wrench,
  "knowledge-work": BookOpen,
  business: Briefcase,
  operations: Factory,
  "personal-on-prem": Lock,
};

export function categoryIcon(id) {
  return CATEGORY_ICONS[id] || Route;
}

const LEVEL_ICONS = { free: Feather, fast: Zap, general: Gauge, strong: Dumbbell, max: Crown };

export function levelIcon(id) {
  return LEVEL_ICONS[id] || Gauge;
}

const GROUP_ICONS = {
  private: Lock,
  plan: Compass,
  review: ScanSearch,
  implement: Hammer,
  ask: MessageCircleQuestionMark,
  pictures: ImageIcon,
  moves: ArrowUpDown,
  harness: Settings2,
  other: Route,
};

export function groupIcon(id) {
  return GROUP_ICONS[id] || Route;
}
