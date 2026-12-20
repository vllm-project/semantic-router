import { notFound } from "next/navigation";
import { byId, loadContent } from "@/lib/content";
import { RecipeView, recipeMetadata } from "@/components/RecipeView";

export const dynamicParams = false;

export function generateStaticParams() {
  return loadContent().recipes.map((r) => ({ recipe: r.id }));
}

export async function generateMetadata({ params }) {
  const { recipe: id } = await params;
  const recipe = byId(loadContent().recipes, id);
  return recipe ? recipeMetadata(recipe, `/r/${recipe.id}/`) : {};
}

export default async function RecipePage({ params }) {
  const { recipe: id } = await params;
  const content = loadContent();
  const recipe = byId(content.recipes, id);
  if (!recipe) notFound();
  return <RecipeView content={content} recipe={recipe} pack={recipe.packs.default} />;
}
