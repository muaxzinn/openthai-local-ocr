import fs from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "..");
const srcDir = path.join(root, "node_modules", "onnxruntime-web", "dist");
const dstDir = path.join(root, "public", "ort");

if (!fs.existsSync(srcDir)) {
  console.error("onnxruntime-web dist folder not found:", srcDir);
  process.exit(1);
}

fs.mkdirSync(dstDir, { recursive: true });

let copied = 0;
for (const name of fs.readdirSync(srcDir)) {
  if (
    (name.startsWith("ort-wasm") && (name.endsWith(".wasm") || name.endsWith(".mjs") || name.endsWith(".js")))
  ) {
    fs.copyFileSync(path.join(srcDir, name), path.join(dstDir, name));
    copied += 1;
  }
}

console.log(`Copied ${copied} ORT WASM runtime assets to ${dstDir}`);
