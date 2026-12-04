<script lang="ts">
	import { Plus } from '@lucide/svelte';
	import { DropdownMenu as DropdownMenuPrimitive } from 'bits-ui';
	import { buttonVariants } from '$lib/components/ui/button';
	import { cn } from '$lib/components/ui/utils';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';

	let { webSearchEnabled = $bindable(false) }: { webSearchEnabled?: boolean } = $props();

	const itemClass =
		'group relative flex min-h-9 cursor-pointer items-center gap-3 rounded-sm px-3 py-2 text-sm outline-hidden select-none hover:bg-gray-100 hover:text-black data-highlighted:bg-gray-100 data-highlighted:text-black';
	const iconClass =
		'material-icons shrink-0 text-muted-foreground group-hover:text-black group-data-highlighted:text-black';

	const actions = [
		{ label: 'File upload', icon: 'upload_file' },
		{ label: 'Web search', icon: 'travel_explore' },
		{ label: 'Connectors', icon: 'cable' },
		{ label: 'Flow', icon: 'account_tree' }
	];
</script>

<DropdownMenu.Root>
	<DropdownMenu.Trigger
		class={cn(buttonVariants({ variant: 'ghost', size: 'icon' }), 'size-8')}
		aria-label="More actions"
		title="More actions"
	>
		<Plus class="size-4" aria-hidden="true" />
	</DropdownMenu.Trigger>
	<DropdownMenu.Content
		side="top"
		align="start"
		sideOffset={8}
		collisionPadding={16}
		class="z-[var(--layer-popover)] w-56 max-w-[calc(100vw-2rem)] min-w-0 rounded-lg p-1 shadow-lg"
	>
		{#each actions as action (action.label)}
			{#if action.label === 'Web search'}
				<DropdownMenuPrimitive.CheckboxItem
					bind:checked={webSearchEnabled}
					closeOnSelect={false}
					class={itemClass}
					textValue={action.label}
				>
					<span class={iconClass} aria-hidden="true">{action.icon}</span>
					<span>{action.label}</span>
					<span
						aria-hidden="true"
						class={cn(
							'ml-auto inline-flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 transition-colors',
							webSearchEnabled ? 'bg-blue-600' : 'bg-gray-300'
						)}
					>
						<span
							class={cn(
								'size-4 rounded-full bg-white shadow-xs transition-transform',
								webSearchEnabled ? 'translate-x-4' : 'translate-x-0'
							)}
						></span>
					</span>
				</DropdownMenuPrimitive.CheckboxItem>
				<DropdownMenu.Separator class="mx-0 bg-border" />
			{:else}
				<DropdownMenu.Item class={itemClass} textValue={action.label}>
					<span class={iconClass} aria-hidden="true">{action.icon}</span>
					<span>{action.label}</span>
				</DropdownMenu.Item>
			{/if}
		{/each}
	</DropdownMenu.Content>
</DropdownMenu.Root>
