const CACHE_NAME = "openthai-local-ocr-shell-v1";
const PRECACHE_URLS = [
  "/",
  "/manifest.webmanifest",
  "/models/det.onnx",
  "/models/rec.onnx",
  "/models/rec2.onnx",
  "/models/judge9.onnx",
  "/models/rec_dict.txt",
  "/models/config.json",
  "/models/det.yml",
  "/models/NOTICE",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      for (const url of PRECACHE_URLS) {
        try {
          await cache.add(url);
        } catch {
          // Non-fatal during install if dev asset not ready yet
        }
      }
      self.skipWaiting();
    }),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)),
      ),
    ).then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  // Strictly same-origin only; never cache or proxy external hosts
  if (url.origin !== self.location.origin) return;

  // Cache-first for immutable models & ORT WASM runtime assets
  if (url.pathname.startsWith("/models/") || url.pathname.startsWith("/ort/") || url.pathname.startsWith("/_next/static/")) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async (cache) => {
        const hit = await cache.match(req);
        if (hit) return hit;
        const resp = await fetch(req);
        if (resp.ok) cache.put(req, resp.clone());
        return resp;
      }),
    );
    return;
  }

  // Network-first with offline cache fallback for HTML/navigation
  if (req.mode === "navigate" || url.pathname === "/") {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
          }
          return resp;
        })
        .catch(() => caches.match(req).then((hit) => hit || caches.match("/"))),
    );
  }
});
