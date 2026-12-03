import { apiFetch, apiPost } from '$lib/utils/api-fetch';

export interface CreateChatAgent {
	name: string;
	description?: string;
	instructions?: string;
	instructionsSummary?: string;
	welcomeMessage?: string;
	suggestedPrompts?: string[];
}

export interface ChatAgent {
	id: string;
	name: string;
	description: string;
	instructions: string;
	instructionsSummary: string;
	welcomeMessage: string;
	suggestedPrompts: string[];
	createdBy: string;
	isMine: boolean;
	ownerPermission: boolean;
	lastModified: string;
	inboundAccess: boolean;
}

export class ChatAgentsService {
	static list(): Promise<ChatAgent[]> {
		return apiFetch<ChatAgent[]>('/api/chat-agents', { authOnly: true });
	}

	static get(id: string): Promise<ChatAgent> {
		return apiFetch<ChatAgent>(`/api/chat-agents/${encodeURIComponent(id)}`, { authOnly: true });
	}

	static create(agent: CreateChatAgent): Promise<ChatAgent> {
		return apiPost<ChatAgent>('/api/chat-agents', agent);
	}

	static update(id: string, agent: CreateChatAgent): Promise<ChatAgent> {
		return apiFetch<ChatAgent>(`/api/chat-agents/${encodeURIComponent(id)}`, {
			method: 'PUT',
			body: JSON.stringify(agent)
		});
	}
}
