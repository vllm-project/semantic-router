// A recipe's old address: it sends the reader to the recipe's page with the same query, so an old
// `--recipe` link opens the right selection. Netlify answers it with a 301 first (public/_redirects);
// this page does the same on any other static server, and without JavaScript after a moment.
export function RecipeRedirect({ from, recipe }) {
  const to = `/r/${recipe.id}/`;
  const script = `location.replace(${JSON.stringify(to)}+location.search+location.hash)`;
  return (
    <main className="max-w-xl mx-auto px-4 py-24 text-center space-y-3">
      <meta httpEquiv="refresh" content={`2; url=${to}`} />
      {/* eslint-disable-next-line react/no-danger */}
      <script dangerouslySetInnerHTML={{ __html: script }} />
      <h1 className="text-2xl font-semibold tracking-tight">{recipe.title}</h1>
      <p className="text-muted-foreground">
        The <code className="font-mono">{from}</code> recipe is now {recipe.title}.{" "}
        <a href={to} className="text-accent-text underline underline-offset-2">Open {recipe.title}</a>
      </p>
    </main>
  );
}
