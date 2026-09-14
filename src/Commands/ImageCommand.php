<?php

namespace Ubxty\AzureAi\Commands;

use Illuminate\Console\Command;
use Ubxty\AzureAi\AzureManager;
use Ubxty\CoreAi\Contracts\ImageGenerationOptions;

class ImageCommand extends Command
{
    protected $signature = 'azure:image {prompt : Text prompt for image generation}
                            {--model= : Image deployment id (default: configured image_model)}
                            {--operation=generate : Operation: generate|edit|variation}
                            {--source= : Source image path (required for edit / variation)}
                            {--mask= : Mask image path (edit-only)}
                            {--size=1024x1024 : 1024x1024|1024x1536|1536x1024|auto}
                            {--quality=high : low|medium|high|auto}
                            {--count=1 : Number of images (1..5)}
                            {--output-format=png : png|jpeg|webp}
                            {--background= : auto|transparent (gpt-image-1 series)}
                            {--input-fidelity= : low|high (gpt-image-1 series)}
                            {--out= : Output dir override (default config storage.dir)}
                            {--disk= : Storage disk override}
                            {--connection= : Connection name}
                            {--persist=true : Save to storage disk}
                            {--json : Output envelope as JSON}';

    protected $description = 'Generate, edit, or vary an image via Azure OpenAI';

    public function handle(AzureManager $manager): int
    {
        $prompt = (string) $this->argument('prompt');
        $operation = (string) $this->option('operation');
        if (! in_array($operation, ['generate', 'edit', 'variation'], true)) {
            $this->error("Invalid --operation: {$operation}. Use generate, edit, or variation.");

            return 1;
        }

        $modelId = (string) ($this->option('model') ?: $manager->defaultImageModel() ?: 'gpt-image-1');
        $source = $this->option('source');
        $mask = $this->option('mask');

        if (in_array($operation, ['edit', 'variation'], true) && ! $source) {
            $this->error("--source is required for --operation={$operation}.");

            return 1;
        }

        if ($source !== null) {
            $source = (string) $source;
        }
        if ($mask !== null) {
            $mask = (string) $mask;
        }

        $persist = filter_var($this->option('persist'), FILTER_VALIDATE_BOOLEAN);

        $options = new ImageGenerationOptions(
            n: max(1, (int) $this->option('count')),
            size: (string) $this->option('size') ?: null,
            quality: $this->option('quality') ?: null,
            inputFidelity: $this->option('input-fidelity') ?: null,
            background: $this->option('background') ?: null,
            outputFormat: $this->option('output-format') ?: null,
            persist: $persist,
            disk: $this->option('disk') ?: null,
            dir: $this->option('out') ?: null,
        );

        try {
            $envelope = match ($operation) {
                'generate' => $manager->generateImage($modelId, $prompt, $options, $this->option('connection')),
                'edit' => $manager->editImage($modelId, $prompt, $source, $mask, $options, $this->option('connection')),
                'variation' => $manager->variationImage($modelId, $source, $options, $this->option('connection')),
            };
        } catch (\Throwable $e) {
            $this->error($e->getMessage());

            return 1;
        }

        if ($this->option('json')) {
            $payload = $envelope;
            unset($payload['bytes']);
            $this->line(json_encode($payload, JSON_PRETTY_PRINT));

            return 0;
        }

        $saved = $envelope['path'] ?? null;
        $cost = number_format((float) ($envelope['cost'] ?? 0), 4);
        $latency = (int) ($envelope['latency_ms'] ?? 0);
        $count = $envelope['usage']['image_count'] ?? 1;

        if ($saved) {
            $this->info("[OK] {$modelId} → {$saved} ({$count}× image, \${$cost}, {$latency} ms)");
        } else {
            $this->warn("[OK] {$modelId} (no persistence — pass --persist=true to save)  \${$cost}, {$latency} ms");
        }

        if (! empty($envelope['storage_error'])) {
            $this->warn('Storage error: '.$envelope['storage_error']);
        }

        if (! empty($envelope['url'])) {
            $this->line('URL: '.$envelope['url']);
        }

        return 0;
    }
}
