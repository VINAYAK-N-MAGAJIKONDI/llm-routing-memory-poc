import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "3-Model Routing, Multi-Layer Memory & Critical Support POC",
  description:
    "Technical POC for three-model LLM routing, persistent multi-layer semantic memory, and contextual critical-situation therapist matching.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${inter.className} bg-[#F4F7F5] text-slate-900 antialiased`}>
        {children}
      </body>
    </html>
  );
}
