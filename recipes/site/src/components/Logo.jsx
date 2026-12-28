import { LOGOS, logoSrc } from "@/lib/logos";

// A mark from public/logos/ by id. Decorative unless it carries a label: the name usually sits
// beside it. Single-color marks are painted in the text color through a mask, so they follow
// the theme; a mark with a dark variant swaps it in on the dark theme.
export function Logo({ id, size = 16, label, className = "" }) {
  const logo = LOGOS[id];
  if (!logo) return null;
  const width = Math.round(size * (logo.aspect || 1));
  const a11y = label ? { role: "img", "aria-label": label } : { "aria-hidden": true };
  if (logo.mono) {
    const mask = `url(${logoSrc(id)}) center / contain no-repeat`;
    return (
      <span
        {...a11y}
        className={`inline-block shrink-0 bg-current ${className}`}
        style={{ width, height: size, WebkitMask: mask, mask }}
      />
    );
  }
  const img = (src, extra = "") => (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={src} alt={label || ""} aria-hidden={label ? undefined : true} width={width} height={size} loading="lazy" decoding="async" className={`shrink-0 ${extra} ${className}`} />
  );
  if (logo.dark) {
    return (
      <>
        {img(logoSrc(id), "dark:hidden")}
        {img(logoSrc(id, true), "hidden dark:inline-block")}
      </>
    );
  }
  return img(logoSrc(id));
}

// A decision-model provider's mark: its provider block's logo, else its initial.
export function ProviderMark({ provider, size = 20, className = "" }) {
  if (provider?.logoUrl) {
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={provider.logoUrl} alt="" aria-hidden width={size} height={size} className={`shrink-0 ${className}`} />;
  }
  return (
    <span aria-hidden className={`inline-flex items-center justify-center shrink-0 rounded bg-muted text-[10px] font-bold text-muted-foreground ${className}`} style={{ width: size, height: size }}>
      {(provider?.name || "?").charAt(0)}
    </span>
  );
}
