import "leaflet/dist/leaflet.css";
export const metadata = { title: "RoadSense" };
export default function Layout({ children }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, background: "#dfe2e5", color: "#1d2329", fontFamily: "system-ui" }}>{children}</body>
    </html>
  );
}
