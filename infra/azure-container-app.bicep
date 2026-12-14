// Azure Container Apps deployment — production target
// Deploy: az deployment group create -g <rg> -f infra/azure-container-app.bicep
//         -p environmentName=s2s-prod containerRegistry=<acr>.azurecr.io imageTag=latest

@description('Base name for all resources')
param environmentName string = 's2s-care'

@description('Azure region')
param location string = resourceGroup().location

@description('Container registry FQDN')
param containerRegistry string

@description('Image tag to deploy')
param imageTag string = 'latest'

@description('S2S provider: azure | openai | gemini | mock')
param s2sProvider string = 'azure'

@description('Azure OpenAI endpoint')
@secure()
param azureOpenAIEndpoint string = ''

@description('Azure OpenAI API key (use Key Vault reference in prod)')
@secure()
param azureOpenAIApiKey string = ''

// ── Log Analytics ─────────────────────────────────────────────────────────────
resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: '${environmentName}-logs'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

// ── Container Apps Environment ────────────────────────────────────────────────
resource caEnvironment 'Microsoft.App/managedEnvironments@2023-05-01' = {
  name: '${environmentName}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
  }
}

// ── Container App ─────────────────────────────────────────────────────────────
resource containerApp 'Microsoft.App/containerApps@2023-05-01' = {
  name: '${environmentName}-app'
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    managedEnvironmentId: caEnvironment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'           // supports WebSocket upgrades
        allowInsecure: false
      }
      registries: [
        {
          server: containerRegistry
          identity: 'system'
        }
      ]
      secrets: [
        { name: 'azure-openai-key', value: azureOpenAIApiKey }
      ]
    }
    template: {
      containers: [
        {
          name: 's2s-backend'
          image: '${containerRegistry}/s2s-customer-care:${imageTag}'
          resources: {
            cpu: json('1.0')
            memory: '2Gi'
          }
          env: [
            { name: 'S2S_PROVIDER',               value: s2sProvider }
            { name: 'AZURE_OPENAI_ENDPOINT',       value: azureOpenAIEndpoint }
            { name: 'AZURE_OPENAI_API_KEY',        secretRef: 'azure-openai-key' }
            { name: 'AZURE_OPENAI_DEPLOYMENT',     value: 'gpt-4o-realtime-preview' }
            { name: 'MAX_CALL_DURATION_S',         value: '600' }
            { name: 'LOG_LEVEL',                   value: 'INFO' }
            { name: 'TELEMETRY_ENABLED',           value: 'true' }
          ]
          probes: [
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 5
              periodSeconds: 10
            }
            {
              type: 'Liveness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 10
              periodSeconds: 30
            }
          ]
        }
      ]
      scale: {
        minReplicas: 2
        maxReplicas: 20
        rules: [
          {
            name: 'websocket-scale'
            custom: {
              type: 'azure-pipelines'    // Replace with KEDA WebSocket scaler in real prod
              metadata: { targetConcurrentRequests: '50' }
            }
          }
        ]
      }
    }
  }
}

output appUrl string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
output appPrincipalId string = containerApp.identity.principalId
