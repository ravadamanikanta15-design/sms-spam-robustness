import "@fontsource-variable/inter/index.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./globals.css";

export const metadata = {
  title: "SignalLab | SMS Robustness Lab",
  description:
    "Compare SMS spam filters under LLM paraphrasing and balanced training.",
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
