import * as readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import {
  END,
  MessagesAnnotation,
  START,
  StateGraph,
  MemorySaver,
} from "@langchain/langgraph";
import { HumanMessage } from "@langchain/core/messages";
import { ChatGroq } from "@langchain/groq";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";

const rl = readline.createInterface({ input, output });

const checkPointer = new MemorySaver();

const tvsTool = new TavilySearch({
  maxResults: 5,
  topic: "general",
});

const tools = [tvsTool];
const toolNode = new ToolNode(tools);

/**
 * Init the LLM
 */

const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  maxRetries: 2,
}).bindTools(tools);

async function callModel(state) {
  console.log("Calling LLM");
  const response = await llm.invoke(state.messages);
  return { messages: [response] };
}

function shouldContinue(state) {
  // console.log("state", state);
  const lastMessage = state.messages.at(-1);

  if (lastMessage.tool_calls.length > 0) {
    return "tools";
  }

  return END;
}

const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", toolNode)
  .addEdge(START, "agent")
  .addEdge("tools", "agent")
  .addConditionalEdges("agent", shouldContinue)
  .compile({ checkpointer: checkPointer });

async function main() {
  while (true) {
    const question = await rl.question("You: ");

    if (question === "/bye") break;

    const result = await workflow.invoke(
      {
        messages: [
          {
            role: "human",
            content: question.trimEnd(),
          },
        ],
        //   messages: [new HumanMessage("Add 3 and 4.")],
      },
      {
        configurable: {
          thread_id: "1",
        },
      }
    );

    const lastMessage = result.messages[result.messages.length - 1];

    console.log("AI:", lastMessage.content);
  }

  rl.close();
}

main();
