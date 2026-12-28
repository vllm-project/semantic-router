import "@fontsource-variable/manrope";
import "@fontsource/fragment-mono";
import "./globals.css";
import localFont from "next/font/local";
import Link from "next/link";
import { loadContent } from "@/lib/content";
import { searchIndex } from "@/lib/catalog";
import { OG_IMAGE, SITE, THEME_SCRIPT } from "@/lib/site";
import { SiteNav } from "@/components/SiteNav";
import { ThemeToggle } from "@/components/ThemeToggle";
import { SearchBox } from "@/components/SearchBox";

export const metadata = {
  metadataBase: new URL(SITE.url),
  title: { default: SITE.name, template: `%s | ${SITE.name}` },
  description: SITE.description,
  icons: { icon: [{ url: "/brand/vllm-sr-mark.svg", type: "image/svg+xml" }, { url: "/brand/vllm.png", type: "image/png" }] },
  openGraph: {
    type: "website", siteName: SITE.name, title: SITE.name, description: SITE.description, url: SITE.url,
    images: [OG_IMAGE],
  },
  twitter: { card: "summary_large_image", title: SITE.name, description: SITE.description, images: [OG_IMAGE.url] },
};

export const viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#0a0c10" },
  ],
};

// The Latin subsets, preloaded with a fallback sized to their metrics, so text doesn't re-wrap when
// they arrive; Fontsource's CSS above serves the other subsets.
const sans = localFont({
  src: "../../node_modules/@fontsource-variable/manrope/files/manrope-latin-wght-normal.woff2",
  weight: "200 800",
  variable: "--font-manrope",
  display: "swap",
});
const mono = localFont({
  src: "../../node_modules/@fontsource/fragment-mono/files/fragment-mono-latin-400-normal.woff2",
  weight: "400",
  variable: "--font-fragment",
  display: "swap",
  adjustFontFallback: false,
});

const FOOTER = [
  { title: "Recipes", links: [["Router mode", "/"], ["Engine mode", "/engine/"], ["Harness support", "/harnesses/"], ["Changelog", "/changelog/"]] },
  { title: "Project", links: [["Documentation", SITE.docs], ["Recipes on GitHub", SITE.recipesTree], ["Report an issue", `${SITE.repo}/issues`]] },
  { title: "Credits", links: [["vLLM Recipes", SITE.vllmRecipes], ["Logo sources", "/logos/SOURCES.json"]] },
];

// What the search offers before anything is typed, with the new models.
const suggestions = (content) => ["software-engineering", "private-assistant", ...content.decisionModels.filter((dm) => dm.isNew).map((dm) => dm.id), "claude-code"];

export default function RootLayout({ children }) {
  const content = loadContent();
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`} suppressHydrationWarning>
      <head>
        {/* eslint-disable-next-line react/no-danger */}
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="antialiased bg-background text-foreground min-h-screen flex flex-col font-sans">
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-background focus:px-3 focus:py-2 focus:shadow">
          Skip to content
        </a>
        <header className="sticky top-0 z-30 border-b border-border bg-background/85 backdrop-blur-md">
          <div className="wrap flex h-16 items-center gap-6 lg:gap-9">
            <Link prefetch={false} href="/" className="flex shrink-0 items-center gap-3 transition-opacity hover:opacity-80" aria-label="vLLM-SR Recipes home">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-mark.svg" alt="" width={24} height={24} className="size-6 sm:hidden" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.light.png" alt="vLLM Semantic Router" width={92} height={30} className="hidden h-7 w-auto sm:block sm:dark:hidden" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.white.png" alt="vLLM Semantic Router" width={73} height={30} className="hidden h-7 w-auto sm:dark:block" />
              <span className="text-[17px] font-semibold tracking-[-0.02em]">Recipes</span>
            </Link>
            <SiteNav className="hidden lg:flex" />
            <div className="ml-auto flex min-w-0 items-center gap-1.5">
              <SearchBox index={searchIndex(content)} suggestions={suggestions(content)} />
              <ThemeToggle />
            </div>
          </div>
          <SiteNav className="wrap flex h-12 overflow-x-auto border-t border-border lg:hidden" />
        </header>

        <div id="main" className="flex-1">{children}</div>

        <footer className="dark border-t border-border bg-background text-foreground">
          <div className="wrap grid gap-x-16 gap-y-12 py-16 sm:grid-cols-3 lg:grid-cols-[minmax(0,2fr)_repeat(3,minmax(0,1fr))]">
            <div className="sm:col-span-3 lg:col-span-1">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.white.png" alt="vLLM Semantic Router" width={73} height={30} className="h-8 w-auto" />
              <p className="mt-5 max-w-xs text-small text-muted-foreground">Routing recipes and open decision models for the vLLM Semantic Router. Apache-2.0.</p>
            </div>
            {FOOTER.map((group) => (
              <nav key={group.title} aria-label={group.title}>
                <p className="text-small font-semibold">{group.title}</p>
                <ul className="mt-4 space-y-3 text-small text-muted-foreground">
                  {group.links.map(([label, href]) => (
                    <li key={href}>
                      {href.startsWith("/") && href.endsWith("/")
                        ? <Link prefetch={false} href={href} className="transition-colors hover:text-foreground">{label}</Link>
                        : <a href={href} className="transition-colors hover:text-foreground">{label}</a>}
                    </li>
                  ))}
                </ul>
              </nav>
            ))}
          </div>
        </footer>
      </body>
    </html>
  );
}
