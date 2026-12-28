/** @type {import('next').NextConfig} */
// NEXT_OUTPUT=export builds static files that the FastAPI server can serve (one-container deploy).
export default { output: process.env.NEXT_OUTPUT === "export" ? "export" : "standalone" };
