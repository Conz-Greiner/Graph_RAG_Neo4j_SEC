import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Neo4j GraphRAG — SEC Filings",
  description: "Agentic GraphRAG over SEC 10-K filings with citation-validated answers",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
