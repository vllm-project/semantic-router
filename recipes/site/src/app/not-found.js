import Link from "next/link";

export default function NotFound() {
  return (
    <main className="max-w-xl mx-auto px-4 py-20 text-center">
      <h1 className="text-2xl font-bold tracking-tight">Page not found</h1>
      <p className="text-sm text-muted-foreground mt-2">That recipe or page doesn&apos;t exist.</p>
      <Link prefetch={false} href="/" className="inline-block mt-6 text-vsr-blue-strong dark:text-vsr-blue hover:underline">Browse the routing recipes</Link>
    </main>
  );
}
