import { notFound } from "next/navigation";
import { byId, loadContent } from "@/lib/content";
import { RecipeView, recipeMetadata } from "@/components/RecipeView";

export const dynamicParams = false;

export function generateStaticParams() {
  return loadContent().recipes.flatMap((r) => r.packs.validated.map((pack) => ({ recipe: r.id, pack })));
}

export async function generateMetadata({ params }) {
  const { recipe: id } = await params;
  const recipe = byId(loadContent().recipes, id);
  return recipe ? recipeMetadata(recipe, `/r/${recipe.id}/`) : {};
}

export default async function RecipePackPage({ params }) {
  const { recipe: id, pack } = await params;
  const content = loadContent();
  const recipe = byId(content.recipes, id);
  if (!recipe || !recipe.packs.validated.includes(pack)) notFound();
  return <RecipeView content={content} recipe={recipe} pack={pack} />;
}
