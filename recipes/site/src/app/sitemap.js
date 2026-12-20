import { loadContent } from "@/lib/content";
import { SITE } from "@/lib/site";

export const dynamic = "force-static";

export default function sitemap() {
  const content = loadContent();
  const page = (path, lastModified) => ({ url: `${SITE.url}${path}`, ...(lastModified ? { lastModified } : {}) });
  return [
    page("/"),
    page("/engine/"),
    page("/changelog/"),
    ...content.recipes.map((r) => page(`/r/${r.id}/`, r.dateUpdated)),
    ...content.decisionModels.map((dm) => page(`/e/${dm.slug}/`, dm.dateUpdated)),
  ];
}
