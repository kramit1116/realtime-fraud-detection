// Browser check for the analyst UI. Needs the app on $UI_URL (default http://localhost:8000) with demo data.
// Run: node e2e/ui_check.mjs   (uses the globally installed playwright)
import { createRequire } from "node:module";
const { chromium } = createRequire(import.meta.url)("playwright");
const base = process.env.UI_URL ?? "http://localhost:8000";
const shots = process.env.SHOTS ?? "docs/screenshots";
const fail = (m) => { console.error("FAIL:", m); process.exitCode = 1; };
const browser = await chromium.launch();

// 1. Flow with the keyboard only: queue -> first alert -> mark fraud -> label appears and leaves the open queue.
{
  const page = await browser.newPage();
  await page.goto(base);
  const first = page.locator("table.queue tbody tr").first().locator("a");
  const href = await first.getAttribute("href");
  await page.keyboard.press("Tab"); // skip link
  let focusedLink = false;
  for (let i = 0; i < 12 && !focusedLink; i++) {
    await page.keyboard.press("Tab");
    focusedLink = await first.evaluate((el) => el === document.activeElement);
  }
  if (!focusedLink) fail("first alert link is not reachable with Tab");
  await page.keyboard.press("Enter");
  await page.waitForURL(`**${href}`);
  await page.getByLabel("Note (optional").fill("checked with the cardholder");
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter"); // first button: Mark fraud
  await page.waitForSelector("text=Saved: marked fraud");
  if (!(await page.content()).includes("checked with the cardholder")) fail("note not shown");
  await page.goto(`${base}/?status=open`);
  if ((await page.locator(`a[href="${href}"]`).count()) !== 0) fail("reviewed alert still in the open queue");
  await page.goto(`${base}/?status=reviewed`);
  if ((await page.locator(`a[href="${href}"]`).count()) !== 1) fail("reviewed alert missing from reviewed queue");
  await page.close();
}

// 2. Layout at three widths: no horizontal scroll, screenshots for the README.
for (const [name, width, height] of [["mobile", 390, 844], ["tablet", 820, 1100], ["desktop", 1440, 900]]) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  for (const [label, path] of [["queue", "/?status=open"], ["alert", await (async () => {
    await page.goto(`${base}/?status=open`);
    return await page.locator("table.queue tbody tr a").first().getAttribute("href");
  })()]]) {
    await page.goto(base + path);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    if (overflow > 0) fail(`${label} overflows by ${overflow}px at ${width}px`);
    await page.screenshot({ path: `${shots}/${label}-${name}.png`, fullPage: true });
  }
  await page.close();
}

// 3. Empty state.
{
  const page = await browser.newPage();
  await page.goto(`${base}/?min_score=0.999`);
  if ((await page.locator("text=No alerts here").count()) !== 1) fail("empty state missing");
  await page.close();
}
await browser.close();
console.log(process.exitCode ? "browser check failed" : "browser check passed");
