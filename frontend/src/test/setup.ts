import '@testing-library/jest-dom/vitest';
import { afterEach, vi } from 'vitest';
import { cleanup } from '@testing-library/react';

/**
 * Unmount between tests, so a component left mounted by one test cannot be
 * found by the next and make a false pass.
 */
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

/**
 * Recharts measures its container to decide what to draw, and jsdom reports
 * every element as 0x0. Without a size, `ResponsiveContainer` renders
 * nothing and any test touching a chart asserts against an empty box.
 *
 * Stubbing the geometry is the smallest fix that keeps the real components
 * under test rather than mocking Recharts away entirely.
 */
Object.defineProperty(HTMLElement.prototype, 'clientWidth', {
  configurable: true,
  value: 800,
});
Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
  configurable: true,
  value: 400,
});

globalThis.ResizeObserver ??= class {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
} as unknown as typeof ResizeObserver;
