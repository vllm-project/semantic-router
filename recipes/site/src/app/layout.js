import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./globals.css";
import localFont from "next/font/local";
import Link from "next/link";
import { loadContent } from "@/lib/content";
import { searchIndex } from "@/lib/catalog";
import { OG_IMAGE, SITE, THEME_SCRIPT } from "@/lib/site";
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
    { media: "(prefers-color-scheme: dark)", color: "#0e1118" },
  ],
};

const NAV = [
  { href: "/", label: "Recipes", internal: true },
  { href: "/engine/", label: "Engine", internal: true },
  { href: "/harnesses/", label: "Harnesses", internal: true },
  { href: "/changelog/", label: "Changelog", internal: true },
  { href: SITE.docs, label: "Docs" },
  { href: SITE.recipesTree, label: "GitHub" },
];

// The Latin subsets, preloaded with a fallback sized to their metrics, so text doesn't re-wrap when
// they arrive; Fontsource's CSS above serves the other subsets.
const sans = localFont({
  src: "../../node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2",
  weight: "100 900",
  variable: "--font-inter",
  display: "swap",
});
const mono = localFont({
  src: "../../node_modules/@fontsource-variable/jetbrains-mono/files/jetbrains-mono-latin-wght-normal.woff2",
  weight: "100 800",
  variable: "--font-jetbrains",
  display: "swap",
});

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
        <header className="border-b border-border bg-background/85 backdrop-blur-md sticky top-0 z-30">
          <div className="max-w-[1480px] mx-auto px-4 sm:px-6 h-14 flex items-center gap-3 sm:gap-5">
            <Link prefetch={false} href="/" className="flex items-center gap-2.5 hover:opacity-80 transition-opacity group shrink-0" aria-label="vLLM-SR Recipes home">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-mark.svg" alt="" width={24} height={24} className="h-6 w-6 sm:hidden" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.light.png" alt="vLLM Semantic Router" width={92} height={30} className="hidden sm:block sm:dark:hidden h-7 w-auto" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.white.png" alt="vLLM Semantic Router" width={73} height={30} className="hidden sm:dark:block h-7 w-auto" />
              <span className="hidden sm:inline text-muted-foreground/50 font-light text-xl leading-none" aria-hidden>/</span>
              <span className="hidden sm:inline font-semibold text-[15px] group-hover:text-accent-text transition-colors">Recipes</span>
            </Link>
            <div className="flex-1 flex justify-center min-w-0">
              <SearchBox index={searchIndex(content)} suggestions={suggestions(content)} />
            </div>
            <nav aria-label="Site" className="flex items-center gap-4 text-[13px] text-muted-foreground shrink-0">
              {NAV.map((item) => item.internal ? (
                <Link prefetch={false} key={item.href} href={item.href} className="hover:text-foreground transition-colors hidden lg:inline">{item.label}</Link>
              ) : (
                <a key={item.href} href={item.href} className="hover:text-foreground transition-colors hidden lg:inline">{item.label}</a>
              ))}
              <ThemeToggle />
            </nav>
          </div>
        </header>

        <div id="main" className="flex-1">{children}</div>

        <footer className="border-t border-border mt-auto">
          <div className="max-w-[1480px] mx-auto px-4 sm:px-6 py-5 text-xs text-muted-foreground flex flex-wrap gap-x-5 gap-y-2">
            <Link prefetch={false} href="/" className="hover:text-foreground transition-colors">Router mode</Link>
            <Link prefetch={false} href="/engine/" className="hover:text-foreground transition-colors">Engine mode</Link>
            <Link prefetch={false} href="/harnesses/" className="hover:text-foreground transition-colors">Harness support</Link>
            <Link prefetch={false} href="/changelog/" className="hover:text-foreground transition-colors">Changelog</Link>
            <a href={SITE.docs} className="hover:text-foreground transition-colors">Documentation</a>
            <a href={SITE.recipesTree} className="hover:text-foreground transition-colors">Recipes on GitHub</a>
            <a href={`${SITE.repo}/issues`} className="hover:text-foreground transition-colors">Report an issue</a>
            <a href={SITE.vllmRecipes} className="hover:text-foreground transition-colors">vLLM Recipes</a>
            <a href="/logos/SOURCES.json" className="hover:text-foreground transition-colors">Logo sources</a>
            <span className="ml-auto">Apache-2.0 · vLLM Semantic Router</span>
          </div>
        </footer>
      </body>
    </html>
  );
}
