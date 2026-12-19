import { spawn, type ChildProcessWithoutNullStreams } from 'child_process';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: NodeJS.Timeout;
}

class PythonEngineBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private ready = false;
  private unavailable = false;
  private restartCount = 0;
  private readonly maxRestarts = 2;
  private statusData: Record<string, unknown> | null = null;
  private startupError: string | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private restarting = false;

  constructor() {
    this.start();
  }

  private start(): void {
    const scriptPath = path.join(__dirname, 'python_engine', 'api_bridge.py');
    const csvPath = path.join(__dirname, 'python_engine', 'data', 'vocabulary.csv');
    if (!fs.existsSync(scriptPath) || !fs.existsSync(csvPath)) {
      this.unavailable = true;
      this.startupError = 'Python engine files are not present in this runtime.';
      return;
    }

    this.ready = false;
    this.startupError = null;

    let proc: ChildProcessWithoutNullStreams;
    try {
      proc = spawn('python3', [scriptPath], {
        cwd: __dirname,
        stdio: ['pipe', 'pipe', 'pipe'],
      });
    } catch (err) {
      this.unavailable = true;
      this.startupError = err instanceof Error ? err.message : 'Unable to spawn python3';
      return;
    }
    this.proc = proc;

    const rl = readline.createInterface({ input: proc.stdout });
    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      try {
        const msg = JSON.parse(trimmed) as {
          type?: string;
          id?: number;
          ok?: boolean;
          data?: unknown;
          error?: string;
        };

        if (msg.type === 'ready' && msg.data && typeof msg.data === 'object') {
          this.ready = true;
          this.restartCount = 0;
          this.statusData = msg.data as Record<string, unknown>;
          return;
        }

        if (typeof msg.id === 'number') {
          const entry = this.pending.get(msg.id);
          if (entry) {
            clearTimeout(entry.timer);
            this.pending.delete(msg.id);
            if (msg.ok) {
              entry.resolve(msg.data);
            } else {
              entry.reject(new Error(msg.error || 'Python engine returned an error'));
            }
          }
        }
      } catch (err) {
        console.error('Failed to parse Python bridge output:', err);
      }
    });

    proc.stderr.on('data', (chunk: Buffer) => {
      const text = chunk.toString().trim();
      if (text) {
        console.error('[python-engine]', text);
        if (!this.ready) {
          this.startupError = text;
        }
      }
    });

    proc.on('error', (err) => {
      this.unavailable = true;
      this.startupError = err.message;
      this.rejectAll(err);
    });

    proc.on('exit', (code) => {
      this.ready = false;
      this.proc = null;
      this.rejectAll(new Error(`Python engine exited (code ${code ?? 'unknown'})`));
      if (!this.restarting && !this.unavailable && this.restartCount < this.maxRestarts) {
        this.restarting = true;
        this.restartCount++;
        setTimeout(() => {
          this.restarting = false;
          this.start();
        }, 1500);
      } else if (this.restartCount >= this.maxRestarts) {
        this.unavailable = true;
      }
    });
  }

  private rejectAll(err: Error): void {
    for (const [, entry] of this.pending) {
      clearTimeout(entry.timer);
      entry.reject(err);
    }
    this.pending.clear();
  }

  public getStatus(): Record<string, unknown> {
    if (this.ready && this.statusData) {
      return this.statusData;
    }
    return {
      ready: false,
      fallbackRequired: this.unavailable,
      error: this.startupError,
    };
  }

  public call(action: 'search' | 'status', payload: Record<string, unknown>): Promise<unknown> {
    if (!this.proc || !this.ready) {
      return Promise.reject(
        new Error(this.startupError || 'Python autocomplete engine is still loading the vocabulary.')
      );
    }

    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error('Python query timed out.'));
      }, 15000);

      this.pending.set(id, { resolve, reject, timer });

      const message = JSON.stringify({ id, action, ...payload }) + '\n';
      this.proc?.stdin.write(message, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(id);
          reject(err);
        }
      });
    });
  }

  public shutdown(): void {
    this.restarting = true;
    this.proc?.kill('SIGTERM');
    this.proc = null;
  }
}

async function startServer(): Promise<void> {
  const app = express();
  const bridge = new PythonEngineBridge();

  app.get('/api/status', (_req: Request, res: Response) => {
    res.json(bridge.getStatus());
  });

  app.get('/api/search', async (req: Request, res: Response) => {
    const rawPrefix = typeof req.query.prefix === 'string' ? req.query.prefix : '';
    const cleaned = rawPrefix.toLowerCase().replace(/[^a-z]/g, '').slice(0, 64);
    const parsedTopK = Number.parseInt(
      typeof req.query.topK === 'string' ? req.query.topK : '5',
      10
    );
    const topK = Number.isFinite(parsedTopK) ? Math.max(1, Math.min(20, parsedTopK)) : 5;

    if (!cleaned) {
      res.json({
        prefix: rawPrefix,
        cleanPrefix: '',
        topK,
        matchCount: 0,
        exactMatch: null,
        pipelines: {},
        hashTableSize: (bridge.getStatus().vocabularySize as number | undefined) ?? 0,
      });
      return;
    }

    try {
      const data = await bridge.call('search', { prefix: cleaned, topK });
      res.json(data);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Search failed';
      const isLoading = message.includes('still loading');
      res.status(isLoading ? 503 : 500).json({ error: message, ready: !isLoading });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req: Request, res: Response) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  const PORT = Number(process.env.PORT) || 3000;
  const server = app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://localhost:${PORT}`);
  });

  const cleanup = () => {
    bridge.shutdown();
    server.close(() => process.exit(0));
  };
  process.on('SIGINT', cleanup);
  process.on('SIGTERM', cleanup);
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
