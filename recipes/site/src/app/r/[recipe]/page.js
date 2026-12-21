import { notFound } from "next/navigation";
import { byId, loadContent } from "@/lib/content";
import { RecipeView, recipeMetadata } from "@/components/RecipeView";
import { RecipeRedirect } from "@/components/RecipeRedirect";

export const dynamicParams = false;

// Each recipe's page, and a page at each of its old ids that sends a reader on with the query kept.
function aliasOf(content, id) {
  return content.recipes.find((r) => r.aliases.includes(id)) || null;
}

export function generateStaticParams() {
  const { recipes } = loadContent();
  return [...recipes.map((r) => ({ recipe: r.id })), ...recipes.flatMap((r) => r.aliases.map((a) => ({ recipe: a })))];
}

export async function generateMetadata({ params }) {
  const { recipe: id } = await params;
  const content = loadContent();
  const recipe = byId(content.recipes, id);
  if (recipe) return recipeMetadata(recipe, `/r/${recipe.id}/`);
  const target = aliasOf(content, id);
  return target ? { title: `${target.title} routing recipe`, robots: { index: false }, alternates: { canonical: `/r/${target.id}/` } } : {};
}

export default async function RecipePage({ params }) {
  const { recipe: id } = await params;
  const content = loadContent();
  const recipe = byId(content.recipes, id);
  if (recipe) return <RecipeView content={content} recipe={recipe} />;
  const target = aliasOf(content, id);
  if (!target) notFound();
  return <RecipeRedirect from={id} recipe={target} />;
}
