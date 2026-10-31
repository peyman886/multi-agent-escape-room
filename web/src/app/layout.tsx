import type { Metadata } from "next";
import { JetBrains_Mono, Markazi_Text, Vazirmatn } from "next/font/google";
import "./globals.css";
import { TopNav } from "@/components/TopNav";

const vazir = Vazirmatn({ variable: "--font-vazir", subsets: ["arabic", "latin"], weight: ["400", "500", "700"] });
const markazi = Markazi_Text({ variable: "--font-markazi", subsets: ["arabic", "latin"], weight: ["500", "600", "700"] });
const jetbrains = JetBrains_Mono({ variable: "--font-jetbrains", subsets: ["latin"], weight: ["400", "500"] });

export const metadata: Metadata = {
  title: { default: "عمارت معمایی", template: "%s | عمارت معمایی" },
  description: "Producer–Critic multi-agent system on LangGraph escaping a deterministic text-adventure mansion.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="fa" dir="rtl" className={`${vazir.variable} ${markazi.variable} ${jetbrains.variable}`}>
      <body className="min-h-screen">
        <TopNav />
        <main className="mx-auto w-full max-w-[1280px] px-4 pb-16 md:px-8">{children}</main>
      </body>
    </html>
  );
}
