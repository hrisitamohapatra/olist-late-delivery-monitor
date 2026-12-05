/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],

  server: {
    // There is deliberately no `host` key here, and `--host` is never passed
    // on the command line. Vite's default binds to localhost only; setting a
    // host would publish this dev server to every machine on the network,
    // which is not something a dashboard for a local API should do.
    port: 5173,

    // Fail loudly rather than quietly moving to 5174 if the port is taken.
    // The API's CORS policy allows exactly one origin,
    // http://localhost:5173, so a silent port change would produce a
    // dashboard where every request fails for a reason that looks like a
    // bug in the API.
    strictPort: true,
  },

  build: {
    outDir: 'dist',
    // Source maps so a production build can still be debugged. They expose
    // the frontend source, which is fine: it is in the repository anyway and
    // holds no secrets.
    sourcemap: true,
  },

  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
