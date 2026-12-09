<?php

namespace Ubxty\AzureAi\Client;

use Illuminate\Http\Client\Response;
use Illuminate\Support\Facades\Cache;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Log;
use Ubxty\AzureAi\Events\AzureKeyRotated;
use Ubxty\AzureAi\Events\AzureRateLimited;
use Ubxty\AzureAi\Exceptions\AzureException;
use Ubxty\CoreAi\Contracts\ImageGenerationOptions;
use Ubxty\CoreAi\Contracts\ImageResult;
use Ubxty\CoreAi\Contracts\ImageUsage;
use Ubxty\CoreAi\Exceptions\ConfigurationException;
use Ubxty\CoreAi\Exceptions\RateLimitException;
use Ubxty\CoreAi\Models\ModelSpecResolver;
use Ubxty\CoreAi\Standards\OpenAI\OpenAIClient;

/**
 * Azure-specific Chat Completions client.
 *
 * Extends core-ai's OpenAIClient and overrides only the Azure-specific
 * hooks: v1 vs traditional endpoint URL/auth shimming, the
 * `max_tokens` → `max_completion_tokens` swap, Azure deployment listing,
 * Azure-friendly error mapping, and the Azure event hooks. The wire
 * format (request body, SSE parsing, cache-marker injection) is
 * inherited from core-ai/Standards/OpenAI.
 *
 * BC guarantee: every public method that v2.1.x callers used still
 * exists with the same signature — converse(), converseStream(),
 * testConnection(), listModels(), fetchModels(), listDeployments(),
 * getCredentialManager(), setModelsCacheTtl(), setPromptCachePoints(),
 * setRetryAfterSeconds().
 */
class AzureClient extends OpenAIClient
{
    private AzureEndpointResolver $endpointResolver;

    public function __construct(
        AzureCredentialManager $credentials,
        int $maxRetries = 3,
        int $baseDelay = 2,
        ?AzureEndpointResolver $endpointResolver = null,
    ) {
        parent::__construct($credentials, $maxRetries, $baseDelay);
        $this->endpointResolver = $endpointResolver ?? new AzureEndpointResolver();
    }

    public function platformName(): string
    {
        return 'Azure OpenAI';
    }

    // ─────────────────────────────────────────────────────────
    //  OpenAIClient hooks overridden for Azure
    // ─────────────────────────────────────────────────────────

    protected function chatUrl(string $endpoint, string $modelId, array $key): string
    {
        $apiVersion = (string) ($key['api_version'] ?? '2024-10-21');

        return $this->endpointResolver->chatUrl($endpoint, $modelId, $apiVersion);
    }

    protected function authHeaders(string $endpoint, array $key, ?string $idempotencyKey): array
    {
        $headers = $this->endpointResolver->authHeaders($endpoint, (string) ($key['api_key'] ?? ''))
            + ['Content-Type' => 'application/json'];

        if ($idempotencyKey !== null && $idempotencyKey !== '') {
            $headers['Idempotency-Key'] = $idempotencyKey;
        }

        return $headers;
    }

    protected function resolveModelId(string $modelId, array $key): string
    {
        return $modelId;
    }

    /**
     * Azure-specific request-body adjustment:
     *   - v1 endpoints use `max_completion_tokens` + a `model` field
     *   - traditional deployments use `max_tokens` + deployment-in-URL
     *
     * The inherited body shape already has `max_tokens`; we swap it
     * and add `model` only when the endpoint is v1.
     */
    protected function buildRequest(
        array $messages,
        string $systemPrompt,
        int $maxTokens,
        float $temperature,
        array $tools,
        ?\Ubxty\CoreAi\Contracts\ToolChoice $toolChoice,
        ?\Ubxty\CoreAi\Contracts\StructuredSchema $schema,
        ?array $cacheAnchors,
        string $modelId,
        array $key,
    ): array {
        $body = parent::buildRequest(
            $messages, $systemPrompt, $maxTokens, $temperature,
            $tools, $toolChoice, $schema, $cacheAnchors, $modelId, $key,
        );

        $endpoint = (string) ($key['endpoint'] ?? '');
        if ($this->endpointResolver->isV1($endpoint)) {
            unset($body['max_tokens']);
            $body['max_completion_tokens'] = $maxTokens;
            $body['model'] = $modelId;
        }

        return $body;
    }

    // ─────────────────────────────────────────────────────────
    //  Azure-specific deployment listing
    // ─────────────────────────────────────────────────────────

    /**
     * List deployed models on the Azure OpenAI resource. AI Foundry
     * project endpoints don't expose this route, so they degrade
     * gracefully to an empty list — fetchModels() falls back to the
     * configured default model in that case.
     *
     * @return array<int, array<string, mixed>>
     */
    public function listDeployments(): array
    {
        $key = $this->credentials->current();
        $endpoint = (string) ($key['endpoint'] ?? '');
        $apiVersion = (string) ($key['api_version'] ?? '2024-10-21');
        $apiKey = (string) ($key['api_key'] ?? '');
        $base = $this->endpointResolver->dataPlaneBase($endpoint);
        $isV1 = $this->endpointResolver->isV1($endpoint);

        return Cache::remember(
            'azure_ai_deployments_'.md5($base.$apiKey),
            $this->modelsCacheTtl,
            function () use ($base, $apiVersion, $apiKey, $isV1): array {
                $url = "{$base}/openai/deployments?api-version={$apiVersion}";

                $response = Http::withHeaders(['api-key' => $apiKey])->get($url);

                if (! $response->successful() && $isV1) {
                    return [];
                }

                if (! $response->successful()) {
                    throw new AzureException(
                        'Failed to list deployments: HTTP '.$response->status().' — '.$response->body()
                    );
                }

                return $response->json('data') ?? [];
            }
        );
    }

    /**
     * Backwards-compatible alias — kept returning deployments under
     * the `listModels` name in v2.1.x so callers that called
     * `AzureClient::listModels()` directly (not via the manager) keep
     * working.
     *
     * @return array<int, array<string, mixed>>
     */
    public function listModels(): array
    {
        return $this->listDeployments();
    }

    /**
     * Fetch deployments with the normalized shape used by the model
     * picker wizard.
     *
     * @return array<int, array{model_id: string, name: string, context_window: int, max_tokens: int, capabilities: array, input_modalities: array, is_active: bool, provider: string}>
     */
    public function fetchModels(): array
    {
        $deployments = $this->listDeployments();

        return array_map(function (array $deployment): array {
            $modelName = (string) ($deployment['model'] ?? $deployment['id'] ?? '');
            $deploymentId = (string) ($deployment['id'] ?? $modelName);
            $specs = ModelSpecResolver::resolve($modelName);
            $status = (string) ($deployment['status'] ?? 'succeeded');

            $capabilities = (array) ($specs['capabilities'] ?? ['text']);
            $inputModalities = (array) ($specs['input_modalities'] ?? ['text']);

            if (str_contains($modelName, 'vision')
                || str_contains($modelName, 'gpt-4o')
                || str_contains($modelName, 'gpt-4-turbo')) {
                if (! in_array('image', $inputModalities, true)) {
                    $inputModalities[] = 'image';
                }
            }

            return [
                'model_id' => $deploymentId,
                'name' => (string) ($deployment['model'] ?? $deploymentId),
                'context_window' => (int) $specs['context_window'],
                'max_tokens' => (int) $specs['max_tokens'],
                'capabilities' => $capabilities,
                'input_modalities' => $inputModalities,
                'is_active' => $status === 'succeeded',
                'provider' => $this->resolveProvider($modelName),
            ];
        }, $deployments);
    }

    /**
     * Probe the connection. For AI Foundry v1 endpoints there's no
     * `/models` listing route, so we probe via a tiny chat completion
     * instead. "Missed model deployment" errors are treated as a
     * reachable-but-unconfigured success.
     *
     * @return array{success: bool, message: string, response_time: int, model_count?: int}
     */
    public function testConnection(): array
    {
        $start = microtime(true);

        try {
            $key = $this->credentials->current();
            $endpoint = (string) ($key['endpoint'] ?? '');
            $isV1 = $this->endpointResolver->isV1($endpoint);

            if ($isV1) {
                $apiKey = (string) ($key['api_key'] ?? '');
                $base = $this->endpointResolver->normalize($endpoint);
                $defaultModel = (string) config('core-ai.azure_ai.defaults.model', '');

                $body = [
                    'messages' => [['role' => 'user', 'content' => 'hi']],
                    'max_tokens' => 1,
                ];
                if ($defaultModel !== '') {
                    $body['model'] = $defaultModel;
                }

                $response = Http::withHeaders([
                    'Authorization' => "Bearer {$apiKey}",
                    'Content-Type' => 'application/json',
                ])->timeout(15)->post("{$base}/chat/completions", $body);

                $elapsed = (int) ((microtime(true) - $start) * 1000);

                if ($response->successful()) {
                    $model = (string) ($response->json('model') ?? $defaultModel ?: 'unknown');

                    return [
                        'success' => true,
                        'message' => "Connection successful! AI Foundry endpoint responding (model: {$model}).",
                        'response_time' => $elapsed,
                        'model_count' => 1,
                    ];
                }

                $errorMsg = (string) ($response->json('error.message') ?? '');
                if (str_contains(strtolower($errorMsg), 'missed model deployment')
                    || str_contains(strtolower($errorMsg), 'model not found')) {
                    return [
                        'success' => true,
                        'message' => 'Connection successful! AI Foundry endpoint is reachable. Set AZURE_OPENAI_DEFAULT_MODEL in .env to specify a deployment.',
                        'response_time' => $elapsed,
                        'model_count' => 0,
                    ];
                }

                return [
                    'success' => false,
                    'message' => 'AI Foundry endpoint returned HTTP '.$response->status().': '.$errorMsg,
                    'response_time' => $elapsed,
                ];
            }

            $deployments = $this->listDeployments();
            $elapsed = (int) ((microtime(true) - $start) * 1000);

            return [
                'success' => true,
                'message' => 'Connection successful! Found '.count($deployments).' deployment(s).',
                'response_time' => $elapsed,
                'model_count' => count($deployments),
            ];
        } catch (\Throwable $e) {
            return [
                'success' => false,
                'message' => $e->getMessage(),
                'response_time' => (int) ((microtime(true) - $start) * 1000),
            ];
        }
    }

    /**
     * Public wrapper so {@see \Ubxty\AzureAi\AzureManager::embed()} can
     * route through the same v1-detection logic.
     */
    public function embeddingsUrl(string $deploymentId, string $apiVersion): string
    {
        $key = $this->credentials->current();
        $endpoint = (string) ($key['endpoint'] ?? '');

        return $this->endpointResolver->embeddingsUrl($endpoint, $deploymentId, $apiVersion);
    }

    public function getCredentialManager(): AzureCredentialManager
    {
        /** @var AzureCredentialManager $cm */
        $cm = $this->credentials;

        return $cm;
    }

    public function setModelsCacheTtl(int $ttl): static
    {
        $this->modelsCacheTtl = $ttl;

        return $this;
    }

    /**
     * Set the configured cachePoint message anchors.
     *
     * v2.2.3 parity shim — AzureManager::client() calls this after
     * every client build. Parent OpenAIClient reads $promptCachePoints
     * via the HasOpenAIFormatting trait, so the setter just needs to
     * exist; Azure's converse path applies the anchors at request
     * time. Matches the BedrockClient::setPromptCachePoints() shape.
     *
     * @param  string[]  $points
     */
    public function setPromptCachePoints(array $points): static
    {
        $this->promptCachePoints = array_values(array_map('strval', $points));

        return $this;
    }

    /**
     * Legacy v2.1.x converse envelope. Threads modelId into parent
     * AbstractLLMClient::converse() via the `currentModelId` slot.
     *
     * Same shape as {@see \Ubxty\BedrockAi\Client\BedrockClient::converseWithModel()}.
     * AzureManager::platformConverse() calls this; the parent converse()
     * signature has no $modelId first-arg, so direct $client->converse($modelId, ...)
     * would put a string into the messages-array slot.
     *
     * @param  array<int, array{role: string, content: string|array}>  $messages
     * @return array{response: string, input_tokens: int, output_tokens: int, total_tokens: int, cache_read_input_tokens: int, cache_write_input_tokens: int, stop_reason: string, latency_ms: int, model_id: string, key_used: string}
     */
    public function converseWithModel(
        string $modelId,
        array $messages,
        string $systemPrompt = '',
        int $maxTokens = 4096,
        float $temperature = 0.7,
        ?string $idempotencyKey = null,
    ): array {
        $start = microtime(true);
        $this->currentModelId = $modelId;
        $keyLabel = $this->credentials->current()['label'] ?? 'Primary';

        try {
            $result = parent::converse(
                messages: $messages,
                systemPrompt: $systemPrompt,
                maxTokens: $maxTokens,
                temperature: $temperature,
                idempotencyKey: $idempotencyKey,
            );
        } finally {
            $this->currentModelId = null;
        }

        return [
            'response' => $result->text,
            'input_tokens' => $result->usage?->inputTokens ?? 0,
            'output_tokens' => $result->usage?->outputTokens ?? 0,
            'total_tokens' => ($result->usage?->inputTokens ?? 0) + ($result->usage?->outputTokens ?? 0),
            'cache_read_input_tokens' => $result->usage?->cachedReadTokens ?? 0,
            'cache_write_input_tokens' => $result->usage?->cachedWriteTokens ?? 0,
            'stop_reason' => $result->finishReason ?? 'stop',
            'latency_ms' => $result->latencyMs ?: (int) ((microtime(true) - $start) * 1000),
            'model_id' => $result->modelId ?? $modelId,
            'key_used' => $result->keyLabel ?: $keyLabel,
        ];
    }

    /**
     * Streaming variant of {@see converseWithModel()}. Same
     * try/finally pattern to keep currentModelId clean across
     * rate-limit retries.
     *
     * @param  array<int, array{role: string, content: string|array}>  $messages
     * @param  callable(string $chunk): void  $onChunk
     * @return array{response: string, input_tokens: int, output_tokens: int, total_tokens: int, cache_read_input_tokens: int, cache_write_input_tokens: int, stop_reason: string, latency_ms: int, model_id: string, key_used: string}
     */
    public function converseStreamWithModel(
        string $modelId,
        array $messages,
        callable $onChunk,
        string $systemPrompt = '',
        int $maxTokens = 4096,
        float $temperature = 0.7,
        ?string $idempotencyKey = null,
    ): array {
        $start = microtime(true);
        $this->currentModelId = $modelId;
        $keyLabel = $this->credentials->current()['label'] ?? 'Primary';

        try {
            $result = parent::converseStream(
                messages: $messages,
                onDelta: $onChunk,
                systemPrompt: $systemPrompt,
                maxTokens: $maxTokens,
                temperature: $temperature,
                idempotencyKey: $idempotencyKey,
            );
        } finally {
            $this->currentModelId = null;
        }

        return [
            'response' => $result->text,
            'input_tokens' => $result->usage?->inputTokens ?? 0,
            'output_tokens' => $result->usage?->outputTokens ?? 0,
            'total_tokens' => ($result->usage?->inputTokens ?? 0) + ($result->usage?->outputTokens ?? 0),
            'cache_read_input_tokens' => $result->usage?->cachedReadTokens ?? 0,
            'cache_write_input_tokens' => $result->usage?->cachedWriteTokens ?? 0,
            'stop_reason' => $result->finishReason ?? 'stop',
            'latency_ms' => $result->latencyMs ?: (int) ((microtime(true) - $start) * 1000),
            'model_id' => $result->modelId ?? $modelId,
            'key_used' => $result->keyLabel ?: $keyLabel,
        ];
    }

    // ─────────────────────────────────────────────────────────
    //  Azure-specific error mapping (used by parent sendRequest)
    // ─────────────────────────────────────────────────────────

    /**
     * Map a non-2xx response to the platform's friendly exception. Called
     * by the parent's sendRequest/sendStreamingRequest when the upstream
     * returns a non-success status.
     *
     * @throws AzureException|RateLimitException
     */
    protected function handleErrorResponse(Response $response): void
    {
        $status = $response->status();
        $body = $response->json() ?? [];
        $message = (string) ($body['error']['message'] ?? $response->body());

        if ($status === 429) {
            $retryAfter = $response->header('Retry-After');
            if ($retryAfter !== null) {
                $this->setRetryAfterSeconds((int) $retryAfter);
            }
            throw new RateLimitException("429 Too many requests: {$message}", 429);
        }

        throw new AzureException(
            $this->extractFriendlyError("Azure OpenAI HTTP Error: {$status} - {$message}"),
            $status
        );
    }

    protected function extractFriendlyError(string $errorMessage): string
    {
        $friendlyMessages = [
            'invalid_api_key' => 'Invalid API key. Check your AZURE_OPENAI_API_KEY in .env.',
            'Unauthorized' => 'Authentication failed. Check your API key or Azure AD token.',
            'DeploymentNotFound' => 'Deployment not found. Verify the deployment name exists in your Azure OpenAI resource.',
            'model_not_found' => 'Model or deployment not found. Check the deployment ID.',
            'content_filter' => 'Content was blocked by Azure content safety filters.',
            'content_policy' => 'Content was blocked by Azure content safety filters.',
            'content_policy_violation' => 'Content filter: Azure safety system flagged the image.',
            'InvalidPayload' => 'Invalid image-gen params: check size, quality, output_format, n range.',
            'context_length_exceeded' => 'The conversation is too long for this model. Try reducing the message history.',
            'tokens_limit_reached' => 'Token limit exceeded. Reduce max_tokens or the input message length.',
            'rate_limit' => 'Rate limit exceeded. Wait a moment and try again.',
            'server_error' => 'Azure OpenAI service error. Please try again.',
            'Resource not found' => 'Azure OpenAI endpoint not found. Check your AZURE_OPENAI_ENDPOINT.',
            'Invalid image' => 'Invalid input image: PNG or JPEG, ≤ 15 MB.',
            'Image too large' => 'Input image too large: 15 MB hard cap. Resize before sending.',
        ];

        foreach ($friendlyMessages as $needle => $friendly) {
            if (str_contains($errorMessage, $needle)) {
                return $friendly;
            }
        }

        if (strlen($errorMessage) > 200) {
            return substr($errorMessage, 0, 200).'...';
        }

        return $errorMessage;
    }

    // ─────────────────────────────────────────────────────────
    //  Image generation (v2.3) — /images/generations, /images/edits,
    //  /images/variations. Azure OpenAI wire format parallels OpenAI's
    //  Images API. JSON for generate; multipart/form-data for edit and
    //  variation.
    // ─────────────────────────────────────────────────────────

    /**
     * Build the JSON body for /images/generations. Mirrors OpenAI's
     * Images API. The `model` field is added when the endpoint is v1
     * (AI Foundry uses model-in-body instead of deployment-in-URL).
     */
    protected function buildGenerateBody(
        string $prompt,
        ImageGenerationOptions $options,
        string $modelId,
        array $key,
    ): array {
        $n = max(1, (int) ($options->n ?? 1));

        $body = [
            'prompt' => $prompt,
            'n' => $n,
        ];

        if ($options->size !== null && $options->size !== '') {
            $body['size'] = $options->size;
        } elseif ($options->width !== null && $options->height !== null) {
            $body['size'] = "{$options->width}x{$options->height}";
        }

        if ($options->quality !== null && $options->quality !== '') {
            $body['quality'] = $options->quality;
        }

        if ($options->outputFormat !== null && $options->outputFormat !== '') {
            $body['output_format'] = $options->outputFormat;
        }

        if ($options->background !== null && $options->background !== '') {
            $body['background'] = $options->background;
        }

        if ($options->seed !== null) {
            $body['seed'] = $options->seed;
        }

        // input_fidelity is gpt-image-1 series only — omit for DALL-E / FLUX / MAI.
        if ($options->inputFidelity !== null && $options->inputFidelity !== ''
            && (str_contains($modelId, 'gpt-image-1') || str_contains($modelId, 'gpt-image-2'))) {
            $body['input_fidelity'] = $options->inputFidelity;
        }

        if ($this->endpointResolver->isV1((string) ($key['endpoint'] ?? ''))) {
            $body['model'] = $modelId;
        }

        return $body;
    }

    /**
     * POST to /images/generations and parse `data[0].b64_json` into
     * an {@see ImageResult}.
     */
    public function generateImage(
        string $deploymentId,
        string $prompt,
        ?ImageGenerationOptions $options = null,
        ?string $connection = null,
    ): ImageResult {
        $start = microtime(true);
        $key = $this->credentials->current();
        $endpoint = (string) ($key['endpoint'] ?? '');
        $apiVersion = (string) ($key['api_version'] ?? '2024-10-21');
        $keyLabel = (string) ($key['label'] ?? 'Primary');
        $options ??= new ImageGenerationOptions();

        /*
         * The generations endpoint takes JSON and carries no input
         * images. Rather than quietly dropping the references, say so:
         * a caller who wanted the model shown something has asked for
         * the wrong call, and the edit call is the one that sends it.
         */
        if (($options->referenceImages ?? []) !== []) {
            throw new ConfigurationException(
                'The images/generations endpoint cannot carry input images. '
                .'Use editImage, which sends the image being edited and its references together.'
            );
        }

        $url = $this->endpointResolver->imagesUrl($endpoint, $deploymentId, $apiVersion);

        $body = $this->buildGenerateBody($prompt, $options, $deploymentId, $key);
        $n = max(1, (int) ($options->n ?? 1));

        $headers = $this->endpointResolver->authHeaders($endpoint, (string) ($key['api_key'] ?? ''))
            + ['Content-Type' => 'application/json'];

        $response = Http::withHeaders($headers)->timeout(120)->post($url, $body);

        if (! $response->successful()) {
            throw new AzureException(
                $this->extractFriendlyError("Azure OpenAI HTTP Error: {$response->status()} - ".$response->body()),
                $response->status()
            );
        }

        $payload = $response->json() ?? [];
        $first = $payload['data'][0] ?? null;

        if (! is_array($first)) {
            throw new AzureException('Azure image generation returned no image data.');
        }

        $b64 = (string) ($first['b64_json'] ?? '');
        $urlOut = (string) ($first['url'] ?? '');

        if ($b64 === '' && $urlOut !== '') {
            // Some Azure deployments return a URL instead of base64.
            $bytes = @file_get_contents($urlOut);
            if ($bytes === false) {
                throw new AzureException("Azure image-gen returned URL but fetch failed: {$urlOut}");
            }
        } else {
            $bytes = base64_decode($b64, true);
            if ($bytes === false) {
                throw new AzureException('Azure image-gen returned invalid base64.');
            }
        }

        $revisedPrompt = isset($first['revised_prompt']) ? (string) $first['revised_prompt'] : null;
        $mime = $this->detectMime($bytes, $options->outputFormat);

        return new ImageResult(
            bytes: $bytes,
            mimeType: $mime,
            modelId: $deploymentId,
            revisedPrompt: $revisedPrompt,
            keyLabel: $keyLabel,
            latencyMs: (int) ((microtime(true) - $start) * 1000),
            cached: false,
            raw: $payload,
            usage: new ImageUsage(imageCount: $n),
        );
    }

    /**
     * Multipart POST to /images/edits. Source and mask are attached as
     * file uploads; everything else goes in the JSON `image_edit` part.
     */
    public function editImage(
        string $deploymentId,
        string $prompt,
        string $sourceImagePath,
        ?string $maskPath = null,
        ?ImageGenerationOptions $options = null,
        ?string $connection = null,
    ): ImageResult {
        $start = microtime(true);
        $key = $this->credentials->current();
        $endpoint = (string) ($key['endpoint'] ?? '');
        $apiVersion = (string) ($key['api_version'] ?? '2024-10-21');
        $keyLabel = (string) ($key['label'] ?? 'Primary');
        $options ??= new ImageGenerationOptions();

        $this->assertSourceReadable($sourceImagePath);
        if ($maskPath !== null) {
            $this->assertSourceReadable($maskPath);
        }

        $n = max(1, (int) ($options->n ?? 1));

        $url = $this->endpointResolver->imagesEditUrl($endpoint, $deploymentId, $apiVersion);

        $request = Http::withHeaders(
            $this->endpointResolver->authHeaders($endpoint, (string) ($key['api_key'] ?? ''))
        )->timeout(120);

        // Multipart: `image[]` (array form supports n>1) + optional `mask` + `prompt`.
        $sourceBytes = file_get_contents($sourceImagePath);
        $request = $request->attach('image[]', $sourceBytes, basename($sourceImagePath));

        /*
         * The references the model is shown besides the image being
         * edited. They go in the same `image[]` field, in the order they
         * were given, so that the order the caller chose is the order
         * the model sees.
         */
        foreach ($options->referenceImages ?? [] as $reference) {
            $this->assertSourceReadable($reference);

            $request = $request->attach('image[]', file_get_contents($reference), basename($reference));
        }

        if ($maskPath !== null) {
            $maskBytes = file_get_contents($maskPath);
            $request = $request->attach('mask', $maskBytes, basename($maskPath));
        }

        if ($prompt !== '') {
            $request = $request->attach('prompt', $prompt);
        }
        $request = $request->attach('n', (string) $n);

        if ($options->size !== null && $options->size !== '') {
            $request = $request->attach('size', $options->size);
        } elseif ($options->width !== null && $options->height !== null) {
            $request = $request->attach('size', "{$options->width}x{$options->height}");
        }

        if ($options->quality !== null && $options->quality !== '') {
            $request = $request->attach('quality', $options->quality);
        }

        if ($options->outputFormat !== null && $options->outputFormat !== '') {
            $request = $request->attach('output_format', $options->outputFormat);
        }

        if ($options->background !== null && $options->background !== '') {
            $request = $request->attach('background', $options->background);
        }

        if ($options->inputFidelity !== null && $options->inputFidelity !== ''
            && (str_contains($deploymentId, 'gpt-image-1') || str_contains($deploymentId, 'gpt-image-2'))) {
            $request = $request->attach('input_fidelity', $options->inputFidelity);
        }

        $response = $request->post($url);

        if (! $response->successful()) {
            throw new AzureException(
                $this->extractFriendlyError("Azure OpenAI HTTP Error: {$response->status()} - ".$response->body()),
                $response->status()
            );
        }

        $payload = $response->json() ?? [];
        $first = $payload['data'][0] ?? null;

        if (! is_array($first)) {
            throw new AzureException('Azure image edit returned no image data.');
        }

        $b64 = (string) ($first['b64_json'] ?? '');
        if ($b64 === '') {
            throw new AzureException('Azure image edit returned empty base64.');
        }

        $bytes = base64_decode($b64, true);
        if ($bytes === false) {
            throw new AzureException('Azure image edit returned invalid base64.');
        }

        return new ImageResult(
            bytes: $bytes,
            mimeType: $this->detectMime($bytes, $options->outputFormat),
            modelId: $deploymentId,
            revisedPrompt: isset($first['revised_prompt']) ? (string) $first['revised_prompt'] : null,
            keyLabel: $keyLabel,
            latencyMs: (int) ((microtime(true) - $start) * 1000),
            cached: false,
            raw: $payload,
            usage: new ImageUsage(imageCount: $n),
        );
    }

    /**
     * Multipart POST to /images/variations. gpt-image-1 series only.
     */
    public function variationImage(
        string $deploymentId,
        string $sourceImagePath,
        ?ImageGenerationOptions $options = null,
        ?string $connection = null,
    ): ImageResult {
        $start = microtime(true);
        $key = $this->credentials->current();
        $endpoint = (string) ($key['endpoint'] ?? '');
        $apiVersion = (string) ($key['api_version'] ?? '2024-10-21');
        $keyLabel = (string) ($key['label'] ?? 'Primary');
        $options ??= new ImageGenerationOptions();

        $this->assertSourceReadable($sourceImagePath);

        $n = max(1, (int) ($options->n ?? 1));

        $url = $this->endpointResolver->imagesVariationUrl($endpoint, $deploymentId, $apiVersion);

        $sourceBytes = file_get_contents($sourceImagePath);

        $request = Http::withHeaders(
            $this->endpointResolver->authHeaders($endpoint, (string) ($key['api_key'] ?? ''))
        )->timeout(120)->attach('image[]', $sourceBytes, basename($sourceImagePath));

        $request = $request->attach('n', (string) $n);

        if ($options->size !== null && $options->size !== '') {
            $request = $request->attach('size', $options->size);
        } elseif ($options->width !== null && $options->height !== null) {
            $request = $request->attach('size', "{$options->width}x{$options->height}");
        }

        if ($options->quality !== null && $options->quality !== '') {
            $request = $request->attach('quality', $options->quality);
        }

        if ($options->outputFormat !== null && $options->outputFormat !== '') {
            $request = $request->attach('output_format', $options->outputFormat);
        }

        $response = $request->post($url);

        if (! $response->successful()) {
            throw new AzureException(
                $this->extractFriendlyError("Azure OpenAI HTTP Error: {$response->status()} - ".$response->body()),
                $response->status()
            );
        }

        $payload = $response->json() ?? [];
        $first = $payload['data'][0] ?? null;

        if (! is_array($first)) {
            throw new AzureException('Azure image variation returned no image data.');
        }

        $b64 = (string) ($first['b64_json'] ?? '');
        if ($b64 === '') {
            throw new AzureException('Azure image variation returned empty base64.');
        }

        $bytes = base64_decode($b64, true);
        if ($bytes === false) {
            throw new AzureException('Azure image variation returned invalid base64.');
        }

        return new ImageResult(
            bytes: $bytes,
            mimeType: $this->detectMime($bytes, $options->outputFormat),
            modelId: $deploymentId,
            revisedPrompt: null,
            keyLabel: $keyLabel,
            latencyMs: (int) ((microtime(true) - $start) * 1000),
            cached: false,
            raw: $payload,
            usage: new ImageUsage(imageCount: $n),
        );
    }

    /**
     * Detect MIME from bytes (magic-byte sniff), falling back to the
     * explicit output_format the caller asked for.
     */
    private function detectMime(string $bytes, ?string $outputFormat): string
    {
        $sig = substr($bytes, 0, 4);
        if (str_starts_with($bytes, "\x89PNG")) {
            return 'image/png';
        }
        if (str_starts_with($bytes, "\xFF\xD8\xFF")) {
            return 'image/jpeg';
        }
        if (str_starts_with($bytes, 'RIFF') && substr($bytes, 8, 4) === 'WEBP') {
            return 'image/webp';
        }

        if ($outputFormat !== null && $outputFormat !== '') {
            $f = strtolower($outputFormat);

            return match ($f) {
                'png' => 'image/png',
                'jpeg', 'jpg' => 'image/jpeg',
                'webp' => 'image/webp',
                default => 'application/octet-stream',
            };
        }

        return 'image/png';
    }

    /**
     * Minimal file-readability check — the AbstractAiManager's
     * `assertSourceReadable()` enforces the 15 MB size cap before this
     * client is reached. We only re-check existence/readability here as
     * defence-in-depth for callers that route straight to the satellite
     * client (e.g. tests).
     */
    private function assertSourceReadable(string $path): void
    {
        if (! is_file($path) || ! is_readable($path)) {
            throw new AzureException("Source image not readable: {$path}");
        }
    }

    // ─────────────────────────────────────────────────────────
    //  HasRetryLogic event hooks
    // ─────────────────────────────────────────────────────────

    protected function resetPlatformClient(): void
    {
        // No persistent SDK client to reset for Azure (HTTP-based).
    }

    protected function onKeyRotated(array $fromKey, array $toKey, string $reason, string $modelId): void
    {
        Log::warning('Azure OpenAI call failed, trying next key', [
            'error' => $reason,
            'key_label' => $fromKey['label'] ?? 'Unknown',
        ]);

        if (function_exists('event')) {
            event(new AzureKeyRotated(
                fromKeyLabel: $fromKey['label'] ?? 'Unknown',
                toKeyLabel: $toKey['label'] ?? 'Unknown',
                reason: $reason,
                modelId: $modelId,
            ));
        }
    }

    protected function onRateLimitExhausted(string $modelId, array $key, int $retryAttempt): void
    {
        if (function_exists('event')) {
            event(new AzureRateLimited(
                modelId: $modelId,
                keyLabel: $key['label'] ?? 'Unknown',
                retryAttempt: $retryAttempt,
                waitSeconds: 0,
            ));
        }
    }
}