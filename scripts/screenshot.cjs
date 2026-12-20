// Screenshot an HTML report with Playwright's Chromium.
//
//   NODE_PATH="$(npm root -g)" node scripts/screenshot.cjs docs/sample-report.html docs/sample-report.png
//
// CommonJS on purpose: NODE_PATH lets a globally installed playwright resolve, which
// ES modules don't support. Set CHROMIUM_PATH to use a specific browser binary.
const path = require("node:path");
const { chromium } = require("playwright");

async function main() {
  const [input, output, width = "1200", height = "1480"] = process.argv.slice(2);
  if (!input || !output) {
    console.error("usage: screenshot.cjs <input.html> <output.png> [width] [height]");
    process.exit(2);
  }
  const launch = process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {};
  const browser = await chromium.launch(launch);
  try {
    const page = await browser.newPage({
      viewport: { width: Number(width), height: Number(height) },
      deviceScaleFactor: 2,
      colorScheme: "light",
    });
    await page.goto(`file://${path.resolve(input)}`, { waitUntil: "load" });
    await page.screenshot({ path: output, fullPage: false });
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
