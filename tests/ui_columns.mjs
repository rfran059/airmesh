// Regression: desktop left/right columns scroll independently; the page itself
// does not scroll. Stacked (<900px) keeps normal page scrolling and order.
// Run: node tests/ui_columns.mjs   (expects a server, default 127.0.0.9:8090)
import { chromium } from "playwright-core";

const BASE = process.env.AIRMESH_BASE || "http://127.0.0.9:8090/";
const CHROME = process.env.AIRMESH_CHROME || undefined;
const browser = await chromium.launch(CHROME ? { executablePath: CHROME, headless: true } : { headless: true });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
const failures = [];
let checks = 0;
const check = (name, cond, detail = "") => {
  checks++;
  console.log(`${cond ? "PASS" : "FAIL"}  ${name}${detail ? "  — " + detail : ""}`);
  if (!cond) failures.push(name);
};

await page.goto(BASE, { waitUntil: "networkidle" });

const desktop = await page.evaluate(() => {
  const L = document.querySelector(".col.left");
  const R = document.querySelector(".col.right");
  const S = document.querySelector(".statuscard");
  return {
    bodyOverflow: getComputedStyle(document.body).overflow,
    docScrollable: document.documentElement.scrollHeight > innerHeight,
    leftOverflow: getComputedStyle(L).overflowY,
    rightOverflow: getComputedStyle(R).overflowY,
    leftScrollable: L.scrollHeight > L.clientHeight + 20,
    rightScrollable: R.scrollHeight > R.clientHeight + 20,
    statusTop: S.getBoundingClientRect().top,
  };
});
check("desktop page does not scroll", desktop.bodyOverflow === "hidden" && !desktop.docScrollable,
  JSON.stringify(desktop));
check("both columns are independent scroll containers",
  desktop.leftOverflow === "auto" && desktop.rightOverflow === "auto" &&
  desktop.leftScrollable && desktop.rightScrollable);

await page.evaluate(() => { document.querySelector(".col.left").scrollTop = 500; });
await page.waitForTimeout(100);
const leftScrolled = await page.evaluate(() => ({
  winY: window.scrollY,
  left: document.querySelector(".col.left").scrollTop,
  right: document.querySelector(".col.right").scrollTop,
  statusTop: document.querySelector(".statuscard").getBoundingClientRect().top,
}));
check("left column scrolls alone", leftScrolled.left > 400 && leftScrolled.right === 0 && leftScrolled.winY === 0,
  JSON.stringify(leftScrolled));
check("run card stays pinned", Math.abs(leftScrolled.statusTop - desktop.statusTop) < 2);

await page.evaluate(() => { document.querySelector(".col.right").scrollTop = 450; });
await page.waitForTimeout(100);
const rightScrolled = await page.evaluate(() => ({
  winY: window.scrollY,
  left: document.querySelector(".col.left").scrollTop,
  right: document.querySelector(".col.right").scrollTop,
  statusTop: document.querySelector(".statuscard").getBoundingClientRect().top,
}));
check("right column scrolls without moving left or page",
  rightScrolled.right > 350 && rightScrolled.left === leftScrolled.left && rightScrolled.winY === 0,
  JSON.stringify(rightScrolled));
check("run card remains pinned while right column scrolls",
  Math.abs(rightScrolled.statusTop - desktop.statusTop) < 2);

await page.setViewportSize({ width: 700, height: 1200 });
await page.waitForTimeout(350);
const stacked = await page.evaluate(() => {
  const L = document.querySelector(".col.left");
  const P = document.querySelector("#placeSec");
  const S = document.querySelector(".statuscard");
  const V = document.querySelector(".previewstack");
  return {
    bodyOverflow: getComputedStyle(document.body).overflow,
    rightDisplay: getComputedStyle(document.querySelector(".col.right")).display,
    docScrollable: document.documentElement.scrollHeight > innerHeight,
    order: {
      status: Math.round(S.getBoundingClientRect().top),
      place: Math.round(P.getBoundingClientRect().top),
      left: Math.round(L.getBoundingClientRect().top),
      previews: Math.round(V.getBoundingClientRect().top),
    },
    placeBottom: P.getBoundingClientRect().bottom,
    leftTop: L.getBoundingClientRect().top,
    placePos: getComputedStyle(P).position,
  };
});
check("stacked shell returns to page scrolling",
  stacked.bodyOverflow !== "hidden" && stacked.rightDisplay === "contents" && stacked.docScrollable,
  JSON.stringify(stacked));
check("stacked order is status, placement, settings, previews",
  stacked.order.status < stacked.order.place &&
  stacked.order.place < stacked.order.left &&
  stacked.order.left < stacked.order.previews,
  JSON.stringify(stacked.order));
check("stacked order keeps settings after placement", stacked.leftTop > stacked.placeBottom - 2);

await page.evaluate(() => window.scrollTo(0, 1200));
await page.waitForTimeout(300);
const stackedScroll = await page.evaluate(() => {
  const head = document.querySelector("header").getBoundingClientRect();
  const S = document.querySelector(".statuscard").getBoundingClientRect();
  const P = document.querySelector("#placeSec").getBoundingClientRect();
  return {
    winY: window.scrollY,
    headerBottom: Math.round(head.bottom),
    statusTop: Math.round(S.top),
    statusBottom: Math.round(S.bottom),
    placeTop: Math.round(P.top),
    placePos: getComputedStyle(document.querySelector("#placeSec")).position,
  };
});
check("stacked scroll: run card pins beneath the header",
  stackedScroll.winY > 500 && Math.abs(stackedScroll.statusTop - stackedScroll.headerBottom) <= 2,
  JSON.stringify(stackedScroll));
check("stacked scroll: placement pins beneath the run card",
  stackedScroll.placePos === "sticky" &&
  stackedScroll.placeTop >= stackedScroll.statusBottom - 2 &&
  stackedScroll.placeTop <= stackedScroll.statusBottom + 24,
  JSON.stringify(stackedScroll));

// Short phone viewport: placement must stop pinning (it scrolls away with
// the page) while the run card stays pinned below the header and the
// settings form remains reachable.
await page.setViewportSize({ width: 390, height: 844 });
await page.evaluate(() => window.scrollTo(0, 0));
await page.waitForTimeout(350);
const shortTop = await page.evaluate(() => {
  const S = document.querySelector(".statuscard").getBoundingClientRect();
  const P = document.querySelector("#placeSec").getBoundingClientRect();
  const L = document.querySelector(".col.left").getBoundingClientRect();
  return {
    bodyOverflow: getComputedStyle(document.body).overflow,
    placePos: getComputedStyle(document.querySelector("#placeSec")).position,
    order: [S.top, P.top, L.top].map(Math.round),
    docScrollable: document.documentElement.scrollHeight > innerHeight,
  };
});
check("short phone: placement is static and page scrolls",
  shortTop.bodyOverflow !== "hidden" && shortTop.placePos === "static" &&
  shortTop.docScrollable && shortTop.order[0] < shortTop.order[1] && shortTop.order[1] < shortTop.order[2],
  JSON.stringify(shortTop));

await page.evaluate(() => window.scrollTo(0, 1500));
await page.waitForTimeout(300);
const shortScroll = await page.evaluate(() => {
  const head = document.querySelector("header").getBoundingClientRect();
  const S = document.querySelector(".statuscard").getBoundingClientRect();
  const P = document.querySelector("#placeSec").getBoundingClientRect();
  const visibleSettings = [...document.querySelectorAll(".col.left input, .col.left select, .col.left button")]
    .some((el) => {
      const r = el.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && r.bottom > S.bottom && r.top < innerHeight;
    });
  return {
    winY: window.scrollY,
    headerBottom: Math.round(head.bottom),
    statusTop: Math.round(S.top),
    placeTop: Math.round(P.top),
    vh: innerHeight,
    visibleSettings,
  };
});
check("short phone scroll: run card stays pinned beneath header",
  shortScroll.winY > 500 && Math.abs(shortScroll.statusTop - shortScroll.headerBottom) <= 2,
  JSON.stringify(shortScroll));
check("short phone scroll: placement scrolls away, settings reachable",
  (shortScroll.placeTop < 0 || shortScroll.placeTop > shortScroll.vh) &&
  shortScroll.visibleSettings,
  JSON.stringify(shortScroll));

await browser.close();
console.log(`\n${failures.length ? "FAIL" : "PASS"}: ${checks - failures.length}/${checks} checks`);
process.exit(failures.length ? 1 : 0);
