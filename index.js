import * as readline from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import {
  END,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { HumanMessage } from "@langchain/core/messages";
import { ChatGroq } from "@langchain/groq";

const rl = readline.createInterface({ input, output });

/**
 * Init the LLM
 */

const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
  temperature: 0,
  maxRetries: 2,
});

async function callModel(state) {
  console.log("Calling LLM");
  const response = await llm.invoke(state.messages);
  return { messages: [response] };
}

const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addEdge(START, "agent")
  .addEdge("agent", END)
  .compile();

async function main() {
  while (true) {
    const question = await rl.question("You: ");

    if (question === "/bye") break;

    const result = await workflow.invoke({
      messages: [
        {
          role: "human",
          content: question,
        },
      ],
      //   messages: [new HumanMessage("Add 3 and 4.")],
    });

    console.log("Final: ", result);
  }

  rl.close();
}

main();
