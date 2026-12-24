// Run one client matrix case with the pinned OpenAI JavaScript client.
// Reads the case from stdin and writes what the client received to stdout.
import { readFileSync } from 'node:fs';
import OpenAI, { OpenAIError } from 'openai';
import { VERSION } from 'openai/version';

// The Router listener takes no key; the client wants one to send.
const API_KEY = 'client-matrix-replay';
const CLIENT_MILLISECONDS = 30_000;

async function completion(client, testCase) {
  const body = { model: testCase.model, ...testCase.request };
  if (testCase.operation !== 'streamed-tool-call') {
    return client.chat.completions.create(body);
  }
  const stream = client.chat.completions.stream(body);
  for await (const _chunk of stream) {
    // A streaming caller reads every chunk before it takes the final completion.
  }
  return stream.finalChatCompletion();
}

async function observe(testCase) {
  const observation = { client_version: VERSION, runtime: `node ${process.versions.node}` };
  const client = new OpenAI({
    apiKey: API_KEY,
    baseURL: testCase.base_url,
    maxRetries: 0,
    timeout: CLIENT_MILLISECONDS,
  });
  let choice;
  try {
    choice = (await completion(client, testCase)).choices[0];
  } catch (error) {
    if (!(error instanceof OpenAIError)) {
      throw error;
    }
    observation.error = {
      class: error.constructor.name,
      status: error.status ?? null,
      code: error.code ?? null,
      message: error.message,
    };
    return observation;
  }
  observation.content = choice.message.content;
  observation.finish_reason = choice.finish_reason;
  observation.tool_calls = (choice.message.tool_calls ?? []).map((call) => ({
    id: call.id,
    name: call.function.name,
    arguments: call.function.arguments,
  }));
  return observation;
}

process.stdout.write(JSON.stringify(await observe(JSON.parse(readFileSync(0, 'utf8')))));
