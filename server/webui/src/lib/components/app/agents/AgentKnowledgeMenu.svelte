<script lang="ts" module>
	export type PreviewKnowledgeMode = 'general' | 'all' | 'specific';
	export type PreviewKnowledgeSelection = {
		mode: PreviewKnowledgeMode;
		sourceIds: string[];
	};
</script>

<script lang="ts">
	import { Check, ChevronDown, Orbit, Plus } from '@lucide/svelte';
	import { DropdownMenu as DropdownMenuPrimitive } from 'bits-ui';
	import { buttonVariants } from '$lib/components/ui/button';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';

	let {
		selection = $bindable<PreviewKnowledgeSelection>({ mode: 'all', sourceIds: [] })
	}: {
		selection?: PreviewKnowledgeSelection;
	} = $props();

	const modes: {
		value: PreviewKnowledgeMode;
		label: string;
		shortLabel: string;
		description: string;
	}[] = [
		{
			value: 'general',
			label: 'General knowledge',
			shortLabel: 'General',
			description: "Get answers from AI's general knowledge."
		},
		{
			value: 'all',
			label: 'All data',
			shortLabel: 'All',
			description: 'General knowledge plus all your data.'
		},
		{
			value: 'specific',
			label: 'Specific data',
			shortLabel: 'Specific',
			description: 'General knowledge plus specific data.'
		}
	];
	// Display examples supplied with the UI template; no knowledge connectors are configured yet.
	const recentSources = [
		{ id: 'proposal-knowledge', name: 'Proposal Knowledge' },
		{ id: 'dxc-it-support-concierge', name: 'DXC IT Support Concierge' }
	];
	const selectedMode = $derived(modes.find((mode) => mode.value === selection.mode) ?? modes[1]);

	function selectSource(id: string, checked: boolean) {
		selection = {
			mode: 'specific',
			sourceIds: checked
				? [...new Set([...selection.sourceIds, id])]
				: selection.sourceIds.filter((sourceId) => sourceId !== id)
		};
	}
</script>

<DropdownMenu.Root>
	<DropdownMenu.Trigger
		class={buttonVariants({ variant: 'outline', size: 'sm' })}
		aria-label={`Knowledge sources: ${selectedMode.label}`}
		title="Select knowledge sources"
	>
		{selectedMode.shortLabel}<ChevronDown class="size-3.5" aria-hidden="true" />
	</DropdownMenu.Trigger>
	<DropdownMenu.Content
		side="top"
		align="start"
		sideOffset={8}
		collisionPadding={16}
		class="z-[var(--layer-popover)] w-[330px] max-w-[calc(100vw-2rem)] min-w-0 rounded-lg p-1 shadow-lg"
	>
		<DropdownMenu.RadioGroup
			value={selection.mode}
			onValueChange={(mode) => (selection = { ...selection, mode: mode as PreviewKnowledgeMode })}
			aria-label="Knowledge scope"
		>
			{#each modes as mode (mode.value)}
				<DropdownMenuPrimitive.RadioItem
					value={mode.value}
					textValue={mode.label}
					class="relative flex min-h-8 cursor-pointer items-center gap-2 rounded-sm py-1.5 pr-4 pl-8 text-sm outline-none select-none data-highlighted:bg-accent data-highlighted:text-accent-foreground"
				>
					{#snippet children({ checked })}
						<span class="pointer-events-none absolute left-2 flex items-center justify-center">
							{#if checked}
								<Check
									class="size-4 text-blue-600 dark:text-blue-400"
									strokeWidth={2.5}
									aria-hidden="true"
								/>
							{/if}
						</span>
						<div class="flex min-w-0 flex-col">
							<span class={checked ? 'font-medium text-blue-600 dark:text-blue-400' : ''}
								>{mode.label}</span
							>
							<span class="text-muted-foreground">{mode.description}</span>
						</div>
					{/snippet}
				</DropdownMenuPrimitive.RadioItem>
			{/each}
		</DropdownMenu.RadioGroup>
		<div class="mt-2 pr-2 pb-2 pl-8">
			<p class="pb-1 text-sm text-muted-foreground">Recently viewed</p>
			<div class="mb-2 flex flex-wrap gap-1">
				{#each recentSources as source (source.id)}
					<DropdownMenuPrimitive.CheckboxItem
						checked={selection.mode === 'specific' && selection.sourceIds.includes(source.id)}
						onCheckedChange={(checked) => selectSource(source.id, checked)}
						closeOnSelect={false}
						textValue={source.name}
						title={source.name}
						aria-label={source.name}
						class="group inline-flex h-6 cursor-pointer items-center gap-1 rounded-full border border-dashed bg-transparent px-2 py-0.5 text-sm text-muted-foreground outline-none hover:bg-accent data-highlighted:bg-accent data-[state=checked]:border-solid data-[state=checked]:text-blue-600 dark:data-[state=checked]:text-blue-400"
					>
						{#snippet children({ checked })}
							<Orbit class="size-4 shrink-0 text-foreground" aria-hidden="true" />
							<span class="max-w-20 truncate">{source.name}</span>
							{#if checked}
								<Check class="size-4 shrink-0" aria-hidden="true" />
							{:else}
								<Plus
									class="size-4 shrink-0 opacity-0 transition-opacity group-hover:opacity-100 group-data-highlighted:opacity-100"
									aria-hidden="true"
								/>
							{/if}
						{/snippet}
					</DropdownMenuPrimitive.CheckboxItem>
				{/each}
			</div>
			<DropdownMenu.Item class="inline-flex h-7 gap-2 rounded-lg px-3 py-1.5" disabled>
				<Plus class="size-4" aria-hidden="true" />Add
			</DropdownMenu.Item>
		</div>
	</DropdownMenu.Content>
</DropdownMenu.Root>
