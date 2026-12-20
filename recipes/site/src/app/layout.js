import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./globals.css";
import Link from "next/link";
import { OG_IMAGE, SITE, THEME_SCRIPT } from "@/lib/site";
import { ThemeToggle } from "@/components/ThemeToggle";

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
  themeColor: "#ffffff",
};

// A phone's header has room for one link; the footer carries the rest.
const NAV = [
  { href: "/", label: "Recipes", internal: true },
  { href: "/harnesses/", label: "Harnesses", internal: true, phone: true },
  { href: "/changelog/", label: "Changelog", internal: true },
  { href: SITE.docs, label: "Docs" },
  { href: SITE.recipesTree, label: "GitHub" },
];

export default function RootLayout({ children }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        {/* eslint-disable-next-line react/no-danger */}
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="antialiased bg-background text-foreground min-h-screen flex flex-col font-sans">
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-background focus:px-3 focus:py-2 focus:shadow">
          Skip to content
        </a>
        <header className="border-b border-border bg-background/95 backdrop-blur-sm sticky top-0 z-30">
          <div className="max-w-[1480px] mx-auto px-4 sm:px-6 h-16 flex items-center gap-3 sm:gap-4">
            <Link prefetch={false} href="/" className="flex items-center gap-3 hover:opacity-80 transition-opacity group shrink-0" aria-label="vLLM-SR Recipes home">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.light.png" alt="vLLM Semantic Router" width={98} height={32} className="h-8 w-auto dark:hidden" />
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src="/brand/vllm-sr-logo.white.png" alt="vLLM Semantic Router" width={78} height={32} className="h-8 w-auto hidden dark:block" />
              <span className="text-muted-foreground/50 font-light text-xl leading-none" aria-hidden>/</span>
              <span className="font-semibold text-base group-hover:text-vsr-blue transition-colors">Recipes</span>
            </Link>
            <nav aria-label="Site" className="ml-auto flex items-center gap-4 text-sm text-muted-foreground">
              {NAV.map((item) => item.internal ? (
                <Link prefetch={false} key={item.href} href={item.href} className={`hover:text-foreground transition-colors ${item.phone ? "" : "hidden sm:inline"}`}>{item.label}</Link>
              ) : (
                <a key={item.href} href={item.href} className="hover:text-foreground transition-colors hidden sm:inline">{item.label}</a>
              ))}
              <ThemeToggle />
            </nav>
          </div>
        </header>

        <div id="main" className="flex-1">{children}</div>

        <footer className="border-t border-border mt-auto">
          <div className="max-w-[1480px] mx-auto px-4 sm:px-6 py-5 text-xs text-muted-foreground flex flex-wrap gap-x-5 gap-y-2">
            <a href={SITE.home} className="hover:text-foreground transition-colors">vllm-sr.ai</a>
            <Link prefetch={false} href="/harnesses/" className="hover:text-foreground transition-colors">Harness support</Link>
            <Link prefetch={false} href="/changelog/" className="hover:text-foreground transition-colors">Changelog</Link>
            <a href={SITE.docs} className="hover:text-foreground transition-colors">Documentation</a>
            <a href={SITE.recipesTree} className="hover:text-foreground transition-colors">Recipes on GitHub</a>
            <a href={`${SITE.repo}/issues`} className="hover:text-foreground transition-colors">Report an issue</a>
            <a href={SITE.vllmRecipes} className="hover:text-foreground transition-colors">vLLM Recipes</a>
            <span className="ml-auto">Apache-2.0 · vLLM Semantic Router</span>
          </div>
        </footer>
      </body>
    </html>
  );
}
