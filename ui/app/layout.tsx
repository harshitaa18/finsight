import "./globals.css";

export const metadata = { title: "FinSight", description: "Ask questions about SEC filings, with page-level citations" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
