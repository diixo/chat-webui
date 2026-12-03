<script lang="ts">
	import { goto } from '$app/navigation';
	import { Check, Library, Link, Pencil, Plug, X } from '@lucide/svelte';
	import { Tabs } from 'bits-ui';
	import { Button } from '$lib/components/ui/button';
	import * as Dialog from '$lib/components/ui/dialog';
	import type { ChatAgent } from '$lib/services/chat-agents.service';
	import { copyToClipboard } from '$lib/utils/clipboard';

	interface Props {
		agent: ChatAgent | null;
		open?: boolean;
		returnFocusTo?: HTMLElement | null;
		onClose?: () => void;
	}

	let { agent, open = $bindable(false), returnFocusTo = null, onClose }: Props = $props();
	let activeTab = $state('knowledge');
	let copied = $state(false);

	$effect(() => {
		if (open) {
			activeTab = 'knowledge';
			copied = false;
		}
	});

	async function copyAgentLink() {
		if (!agent) return;
		const url = new URL(window.location.pathname, window.location.origin);
		url.searchParams.set('agent', agent.id);
		url.hash = '/agents';
		copied = await copyToClipboard(url.toString(), 'Agent link copied');
	}

	async function editAgent() {
		if (!agent?.ownerPermission) return;
		const url = new URL(window.location.href);
		url.searchParams.delete('agent');
		url.hash = `/agents/${encodeURIComponent(agent.id)}`;
		open = false;
		onClose?.();
		await goto(url.toString());
	}
</script>

<Dialog.Root
	{open}
	onOpenChange={(value) => {
		open = value;
		if (!value) onClose?.();
	}}
>
	{#if agent}
		<Dialog.Content
			class="z-[1000001] flex max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] flex-col gap-0 overflow-hidden p-0 sm:max-w-6xl md:max-h-[calc(100dvh-2rem)]"
			showCloseButton={false}
			onCloseAutoFocus={(event) => {
				if (returnFocusTo?.isConnected) {
					event.preventDefault();
					returnFocusTo.focus();
				}
			}}
		>
			<Dialog.Header class="border-b p-5 pr-14 text-left sm:p-6 sm:pr-14">
				<Dialog.Title class="text-xl font-semibold break-words sm:text-2xl"
					>{agent.name}</Dialog.Title
				>
				<Dialog.Description class="sr-only"
					>Details and capabilities for {agent.name}.</Dialog.Description
				>
				<Button
					variant="ghost"
					size="sm"
					class="-ml-2 w-fit text-blue-600 hover:text-blue-600 dark:text-blue-400 dark:hover:text-blue-400"
					onclick={copyAgentLink}
				>
					{#if copied}<Check />{:else}<Link />{/if}
					{copied ? 'Copied' : 'Copy link'}
				</Button>
			</Dialog.Header>
			<Dialog.Close
				class="absolute top-5 right-4 flex size-8 cursor-pointer items-center justify-center rounded-md text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring"
				aria-label="Close"
				data-testid="agent-details-dialog-close-btn"><X class="size-4" /></Dialog.Close
			>

			<div
				class="grid min-h-0 flex-1 gap-6 overflow-y-auto p-5 sm:p-6 md:grid-cols-[minmax(0,3fr)_minmax(0,7fr)]"
			>
				<div class="min-w-0 space-y-6">
					<section aria-labelledby="agent-details-description-title" class="space-y-2">
						<h3 id="agent-details-description-title" class="text-sm font-semibold">Description</h3>
						<p
							class="text-sm leading-relaxed break-words whitespace-pre-wrap text-muted-foreground"
						>
							{agent.description || 'No description provided.'}
						</p>
					</section>
					<section aria-labelledby="agent-details-instructions-title" class="space-y-2">
						<h3 id="agent-details-instructions-title" class="text-sm font-semibold">
							Instructions summary
						</h3>
						<p
							class="text-sm leading-relaxed break-words whitespace-pre-wrap text-muted-foreground"
						>
							{agent.instructionsSummary || 'No instructions summary provided.'}
						</p>
					</section>
					<dl class="grid gap-5 text-sm">
						<div class="space-y-2">
							<dt class="font-semibold">Created by</dt>
							<dd class="break-words text-muted-foreground">{agent.createdBy}</dd>
						</div>
						<div class="space-y-2">
							<dt class="font-semibold">Last modified</dt>
							<dd class="text-muted-foreground">
								<time datetime={agent.lastModified}
									>{new Date(agent.lastModified).toLocaleString()}</time
								>
							</dd>
						</div>
						<div class="space-y-2">
							<dt class="font-semibold">Inbound access</dt>
							<dd class="text-muted-foreground">
								{agent.inboundAccess ? 'Enabled' : 'Not enabled'}
							</dd>
						</div>
					</dl>
				</div>

				<section
					class="min-w-0 border-t pt-6 md:border-t-0 md:border-l md:pt-0 md:pl-6"
					aria-labelledby="agent-capabilities-title"
				>
					<h3 id="agent-capabilities-title" class="text-lg font-semibold">Capabilities</h3>
					<p class="mt-2 text-sm leading-relaxed text-muted-foreground">
						Ask questions about your data, analyze trends, explore topics, or access information
						from your spaces. You can also add action connectors to take actions based on your data.
					</p>
					<Tabs.Root bind:value={activeTab} class="mt-4">
						<Tabs.List class="flex gap-6 border-b" aria-label="Agent capabilities">
							<Tabs.Trigger
								value="knowledge"
								class="border-b-2 border-transparent px-1 py-3 text-sm font-medium text-muted-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=active]:border-blue-600 data-[state=active]:text-blue-600 dark:data-[state=active]:border-blue-400 dark:data-[state=active]:text-blue-400"
								>Knowledge</Tabs.Trigger
							>
							<Tabs.Trigger
								value="actions"
								class="border-b-2 border-transparent px-1 py-3 text-sm font-medium text-muted-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring data-[state=active]:border-blue-600 data-[state=active]:text-blue-600 dark:data-[state=active]:border-blue-400 dark:data-[state=active]:text-blue-400"
								>Actions</Tabs.Trigger
							>
						</Tabs.List>
						<Tabs.Content
							value="knowledge"
							class="flex min-h-44 flex-col items-center justify-center gap-4 px-4 py-8 text-center outline-none focus-visible:ring-2 focus-visible:ring-ring"
						>
							<Library class="size-8 text-muted-foreground" />
							<p class="max-w-md text-sm leading-relaxed text-muted-foreground">
								No spaces found for this chat agent. You can bring in your own <strong
									class="font-medium text-foreground">Knowledge resources</strong
								> in chat.
							</p>
						</Tabs.Content>
						<Tabs.Content
							value="actions"
							class="flex min-h-44 flex-col items-center justify-center gap-4 px-4 py-8 text-center outline-none focus-visible:ring-2 focus-visible:ring-ring"
						>
							<Plug class="size-8 text-muted-foreground" />
							<p class="text-sm text-muted-foreground">
								No actions configured for this chat agent.
							</p>
						</Tabs.Content>
					</Tabs.Root>
				</section>
			</div>

			<Dialog.Footer class="flex-row justify-end border-t p-4 sm:px-6">
				<Button
					variant="outline"
					onclick={editAgent}
					disabled={!agent.ownerPermission}><Pencil />Edit</Button
				>
				<Button class="bg-[rgb(0,145,218)] text-white hover:bg-[rgb(0,120,190)]" disabled
					>Chat</Button
				>
			</Dialog.Footer>
		</Dialog.Content>
	{/if}
</Dialog.Root>
