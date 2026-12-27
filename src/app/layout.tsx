import type { Metadata, Viewport } from "next";
import { BASE_PATH } from "@/lib/base-path";
import "./globals.css";

export const metadata: Metadata = {
  title: "OpenThai 2.2 — Local OCR",
  description:
    "ถ่ายรูปหรือเลือกรูปเพื่ออ่านข้อความภาษาไทยและอังกฤษภายในเครื่องทันที แบบ Offline 100%",
  manifest: `${BASE_PATH}/manifest.webmanifest`,
  appleWebApp: {
    capable: true,
    statusBarStyle: "default",
    title: "OpenThai OCR",
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 5,
  viewportFit: "cover",
  themeColor: "#0f766e",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="th">
      <body>{children}</body>
    </html>
  );
}
