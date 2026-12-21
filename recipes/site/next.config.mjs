/** @type {import('next').NextConfig} */
const nextConfig = {
  // Plain static files: Netlify serves them, and so does any static server for a local preview.
  output: "export",
  // Every page is a directory with an index.html, so `/hybrid-ai/` resolves without server rewrites.
  trailingSlash: true,
  images: { unoptimized: true },
  poweredByHeader: false,
  reactStrictMode: true,
};

export default nextConfig;
