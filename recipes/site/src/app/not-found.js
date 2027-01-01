import Link from "next/link";

export default function NotFound() {
  return (
    <main className="wrap pb-32 pt-20 sm:pt-32">
      <h1 className="text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-display">Nothing here.</h1>
      <p className="mt-6 text-lead text-muted-foreground">That recipe or page doesn&apos;t exist.</p>
      <p className="mt-10 flex flex-wrap gap-3">
        <Link prefetch={false} href="/" className="btn btn-solid">Choose a recipe</Link>
        <Link prefetch={false} href="/engine/" className="btn btn-line">Serve one model</Link>
      </p>
    </main>
  );
}
